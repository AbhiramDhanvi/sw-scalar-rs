/// smith_waterman.rs
/// 
/// A scalar (non-SIMD) implementation of the Smith-Waterman local alignment
/// algorithm, written as a proof-of-concept for the GSoC 2026 proposal:
/// "SIMD-accelerated sequence alignment for `omics`"
/// at St. Jude Children's Research Hospital.
///
/// This is the correctness baseline. The GSoC project will use this scalar
/// version as an oracle to verify the SIMD-accelerated version produces
/// identical scores and alignments.
///
/// Run with:
///   rustc smith_waterman.rs -o sw && ./sw
/// Or in a Cargo project:
///   cargo run

// ---------------------------------------------------------------------------
// Scoring parameters
// ---------------------------------------------------------------------------

/// Simple match/mismatch scoring scheme (no full substitution matrix yet).
/// In the real omics implementation, this will be replaced by BLOSUM62/PAM250.
#[derive(Debug, Clone, Copy)]
pub struct ScoreParams {
    pub match_score: i32,
    pub mismatch: i32,
    pub gap_open: i32,    // affine gap: penalty to open a new gap
    pub gap_extend: i32,  // affine gap: penalty per extended residue
}

impl Default for ScoreParams {
    fn default() -> Self {
        Self {
            match_score: 2,
            mismatch: -1,
            gap_open: -2,
            gap_extend: -1,
        }
    }
}

// ---------------------------------------------------------------------------
// Alignment result
// ---------------------------------------------------------------------------

/// Represents the output of a Smith-Waterman alignment.
/// In the full omics implementation this will carry a CIGAR string,
/// the aligned subsequences, and start/end coordinates on both sequences.
#[derive(Debug)]
pub struct AlignmentResult {
    pub score: i32,
    pub query_start: usize,
    pub query_end: usize,
    pub ref_start: usize,
    pub ref_end: usize,
    pub cigar: String,
    pub aligned_query: String,
    pub aligned_ref: String,
}

// ---------------------------------------------------------------------------
// DP cell — needed for affine gap (3-matrix formulation)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Cell {
    h: i32, // best score ending here (match/mismatch)
    e: i32, // best score with gap in query (deletion in ref)
    f: i32, // best score with gap in ref   (insertion in ref)
}

// ---------------------------------------------------------------------------
// Core algorithm
// ---------------------------------------------------------------------------

/// Runs Smith-Waterman local alignment with affine gap penalties.
///
/// Uses the classic 3-matrix (H, E, F) formulation:
///   H[i][j] = max(0, H[i-1][j-1] + s(qi, rj), E[i][j], F[i][j])
///   E[i][j] = max(H[i][j-1] + gap_open + gap_extend, E[i][j-1] + gap_extend)
///   F[i][j] = max(H[i-1][j] + gap_open + gap_extend, F[i-1][j] + gap_extend)
///
/// The anti-diagonal independence property of this recurrence is exactly what
/// makes SIMD acceleration possible: all cells on the same anti-diagonal can
/// be computed in parallel since they depend only on the *previous* diagonal.
pub fn smith_waterman(query: &[u8], reference: &[u8], params: &ScoreParams) -> AlignmentResult {
    let qlen = query.len();
    let rlen = reference.len();

    // Allocate DP matrix. In the SIMD version this will be stored
    // in a transposed / striped layout for cache efficiency.
    let mut dp = vec![vec![Cell::default(); rlen + 1]; qlen + 1];

    // Track best score position for traceback
    let mut best_score = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;

    // Fill DP matrix
    for i in 1..=qlen {
        for j in 1..=rlen {
            // Substitution score
            let sub = if query[i - 1] == reference[j - 1] {
                params.match_score
            } else {
                params.mismatch
            };

            // E: gap in query (horizontal gap)
            let e_open   = dp[i][j - 1].h + params.gap_open + params.gap_extend;
            let e_extend = dp[i][j - 1].e + params.gap_extend;
            let e = e_open.max(e_extend);

            // F: gap in reference (vertical gap)
            let f_open   = dp[i - 1][j].h + params.gap_open + params.gap_extend;
            let f_extend = dp[i - 1][j].f + params.gap_extend;
            let f = f_open.max(f_extend);

            // H: best score at (i, j) — Smith-Waterman floors at 0
            let h = (dp[i - 1][j - 1].h + sub)
                .max(e)
                .max(f)
                .max(0);

            dp[i][j] = Cell { h, e, f };

            // Track global maximum
            if h > best_score {
                best_score = h;
                best_i = i;
                best_j = j;
            }
        }
    }

    // ------------------------------------------------------------------
    // Traceback from (best_i, best_j) back to score == 0
    // ------------------------------------------------------------------
    let (cigar, aligned_query, aligned_ref, qi_start, rj_start) =
        traceback(&dp, query, reference, best_i, best_j, params);

    AlignmentResult {
        score: best_score,
        query_start: qi_start,
        query_end: best_i,
        ref_start: rj_start,
        ref_end: best_j,
        cigar,
        aligned_query,
        aligned_ref,
    }
}

// ---------------------------------------------------------------------------
// Traceback
// ---------------------------------------------------------------------------

/// CIGAR operation types
#[derive(Debug, Clone, Copy, PartialEq)]
enum CigarOp {
    Match,     // M
    Insert,    // I  (gap in reference)
    Delete,    // D  (gap in query)
}

fn traceback(
    dp: &[Vec<Cell>],
    query: &[u8],
    reference: &[u8],
    start_i: usize,
    start_j: usize,
    params: &ScoreParams,
) -> (String, String, String, usize, usize) {
    let mut ops: Vec<CigarOp> = Vec::new();
    let mut aq: Vec<u8> = Vec::new();
    let mut ar: Vec<u8> = Vec::new();

    let mut i = start_i;
    let mut j = start_j;

    while i > 0 && j > 0 && dp[i][j].h > 0 {
        let h = dp[i][j].h;
        let sub = if query[i - 1] == reference[j - 1] {
            params.match_score
        } else {
            params.mismatch
        };

        if h == dp[i - 1][j - 1].h + sub {
            // Diagonal — match or mismatch
            ops.push(CigarOp::Match);
            aq.push(query[i - 1]);
            ar.push(reference[j - 1]);
            i -= 1;
            j -= 1;
        } else if h == dp[i][j].e {
            // Horizontal gap — insertion in reference
            ops.push(CigarOp::Insert);
            aq.push(query[i - 1]);
            ar.push(b'-');
            j -= 1;
        } else {
            // Vertical gap — deletion from reference
            ops.push(CigarOp::Delete);
            aq.push(b'-');
            ar.push(reference[j - 1]);
            i -= 1;
        }
    }

    // Reverse (we traced backwards)
    ops.reverse();
    aq.reverse();
    ar.reverse();

    // Encode CIGAR string (run-length)
    let cigar = encode_cigar(&ops);
    let aligned_query = String::from_utf8(aq).unwrap();
    let aligned_ref   = String::from_utf8(ar).unwrap();

    (cigar, aligned_query, aligned_ref, i, j)
}

fn encode_cigar(ops: &[CigarOp]) -> String {
    if ops.is_empty() {
        return String::from("*");
    }
    let mut cigar = String::new();
    let mut count = 1usize;
    for w in ops.windows(2) {
        if w[0] == w[1] {
            count += 1;
        } else {
            cigar.push_str(&count.to_string());
            cigar.push(op_char(w[0]));
            count = 1;
        }
    }
    cigar.push_str(&count.to_string());
    cigar.push(op_char(*ops.last().unwrap()));
    cigar
}

fn op_char(op: CigarOp) -> char {
    match op {
        CigarOp::Match  => 'M',
        CigarOp::Insert => 'I',
        CigarOp::Delete => 'D',
    }
}

// ---------------------------------------------------------------------------
// Demo / main
// ---------------------------------------------------------------------------

fn main() {
    let params = ScoreParams::default();

    // Classic textbook example
    let query     = b"ACGTTGCA";
    let reference = b"ACGTGCA";

    println!("=== Smith-Waterman Local Alignment (scalar baseline) ===");
    println!("Query    : {}", std::str::from_utf8(query).unwrap());
    println!("Reference: {}", std::str::from_utf8(reference).unwrap());
    println!("Params   : {:?}", params);
    println!();

    let result = smith_waterman(query, reference, &params);

    println!("Score         : {}", result.score);
    println!("Query  coords : [{}..{}]", result.query_start, result.query_end);
    println!("Ref    coords : [{}..{}]", result.ref_start, result.ref_end);
    println!("CIGAR         : {}", result.cigar);
    println!("Aligned query : {}", result.aligned_query);
    println!("Aligned ref   : {}", result.aligned_ref);

    println!();
    println!("--- Second example: partial match with gap ---");
    let q2 = b"HEAGAWGHEE";
    let r2 = b"PAWHEAE";
    println!("Query    : {}", std::str::from_utf8(q2).unwrap());
    println!("Reference: {}", std::str::from_utf8(r2).unwrap());

    let r2 = smith_waterman(q2, r2, &params);
    println!("Score         : {}", r2.score);
    println!("CIGAR         : {}", r2.cigar);
    println!("Aligned query : {}", r2.aligned_query);
    println!("Aligned ref   : {}", r2.aligned_ref);

    println!();
    println!("NOTE: This scalar implementation is the correctness oracle.");
    println!("The GSoC project builds an SIMD-accelerated version and");
    println!("uses this output as the ground truth for test assertions.");
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_sequences_score_2x_length() {
        let params = ScoreParams { match_score: 2, mismatch: -1, gap_open: -2, gap_extend: -1 };
        let seq = b"ACGT";
        let result = smith_waterman(seq, seq, &params);
        assert_eq!(result.score, 8); // 4 matches × 2
    }

    #[test]
    fn single_mismatch_in_middle() {
        let params = ScoreParams::default();
        let q = b"ACGT";
        let r = b"ACTT";
        let result = smith_waterman(q, r, &params);
        // Best local: "ACG" vs "ACT" or "GT" vs "TT" etc — score should be positive
        assert!(result.score > 0);
    }

    #[test]
    fn empty_sequence_returns_zero_score() {
        let params = ScoreParams::default();
        let result = smith_waterman(b"", b"ACGT", &params);
        assert_eq!(result.score, 0);
    }

    #[test]
    fn cigar_no_gaps_is_all_m() {
        let params = ScoreParams { match_score: 1, mismatch: -10, gap_open: -10, gap_extend: -10 };
        let seq = b"AAAA";
        let result = smith_waterman(seq, seq, &params);
        assert_eq!(result.cigar, "4M");
    }
}
//! The image mask the Engram fill applies, exercised for real.
//!
//! These live in an integration test rather than in `ds41/mod.rs`'s unit tests because this
//! crate's lib test module does not build: `step.rs` carries a test for a register layout that
//! production no longer has (it reads `Counts.radix`, which became `pfsel` and gained two more
//! selectors), and that is another feature's repair. An integration test builds against the
//! library, so it runs - and a mask test that never executes is not a test.
//!
//! The predicate is `dead_at(spans, row, position)`: a span is `(plan row, first, last)` in
//! absolute prompt positions, and the reference marks every image position DEAD, which both gives
//! it an all-pad n-gram and blocks any later position's look-back at it.

use resin_gaudi::ds41::dead_at;

#[test]
fn every_image_span_is_dead_and_the_text_between_is_not() {
    // two images with text between them, in the one row of the step: both intervals are DEAD,
    // the columns between and around them are not
    let media = [(0, 10, 14), (0, 30, 33)];
    assert!(dead_at(&media, 0, 10) && dead_at(&media, 0, 13));
    assert!(!dead_at(&media, 0, 14) && !dead_at(&media, 0, 29));
    assert!(dead_at(&media, 0, 30) && dead_at(&media, 0, 32));
    assert!(!dead_at(&media, 0, 33) && !dead_at(&media, 0, 5));
    // a step with no image: nothing is dead
    assert!(!dead_at(&[], 0, 10));
    // a zero-length span (a chunk that holds no part of it) is not an interval
    assert!(!dead_at(&[(0, 10, 10)], 0, 10));
}

#[test]
fn a_later_chunk_looks_back_into_an_earlier_image_as_dead() {
    // two images in two prefill chunks: the second chunk's n-gram look-back reaches the first
    // image's tokens through the cache, and the reference keeps them DEAD for the whole sequence.
    // So the mask a chunk is given is every span of the prompt, not only its own: with just the
    // second span, position 100 (inside the first image) hashed as a real token into the second
    // image's n-grams, and the model answered the second image with the first's colour.
    let both = [(0, 2, 186), (0, 1988, 2172)];
    assert!(dead_at(&both, 0, 100));
    assert!(dead_at(&both, 0, 2000));
    let only_own = [(0, 1988, 2172)]; // the bug: only this chunk's span
    assert!(!dead_at(&only_own, 0, 100));
    assert!(dead_at(&only_own, 0, 2000));
}

#[test]
fn a_rows_mask_does_not_blank_another_rows_positions() {
    // a batched step: row 0 is text, row 1 carries an image at its positions 10..14. The mask is
    // applied by position, and both rows have a position 10: row 0's must stay live, or a text
    // request's tokens hash as pad because another request in the same step has an image there.
    let media = [(1, 10, 14)];
    assert!(dead_at(&media, 1, 12));
    assert!(!dead_at(&media, 0, 12));
    // a column no row holds is never dead
    assert!(!dead_at(&media, usize::MAX, 12));
}

; Count logically live pixel storage at a phase boundary. Pillow RGB cores
; use four bytes per pixel, the packed stream three, and float32 BGR twelve.
; Row structures, allocator retention, and other process memory are outside
; this model. A reference held elsewhere keeps a core live after local release.
(set-logic QF_NIA)
(declare-const width Int)
(declare-const height Int)
(declare-const columns Int)
(declare-const external-owner Bool)
(assert (and (> width 0) (> height 0) (> columns 0)))
(define-fun padded-bytes () Int (* 4 width height))
(define-fun prefilter-bytes () Int (* 4 columns height))
(define-fun packed-bytes () Int (* 3 width height))
(define-fun float-bytes () Int (* 12 width height))
(define-fun old-cast () Int (+ padded-bytes packed-bytes float-bytes))
(define-fun new-cast () Int (+ (ite external-owner padded-bytes 0) packed-bytes float-bytes))
(define-fun old-vertical () Int (+ prefilter-bytes padded-bytes))
(define-fun new-vertical () Int (+ (ite external-owner prefilter-bytes 0) padded-bytes))

(echo "Releasing the sole image reference before the float cast removes the full RGB core (unsat)")
(push)
(assert (not external-owner))
(assert (distinct (- old-cast new-cast) padded-bytes))
(check-sat)
(pop)

(echo "The vertical stage no longer overlaps the consumed prefilter with the padded strip (unsat)")
(push)
(assert (not external-owner))
(assert (distinct (- old-vertical new-vertical) prefilter-bytes))
(check-sat)
(pop)

(echo "An external owner can retain the same image after local references are dropped (sat)")
(push)
(assert external-owner)
(assert (= old-cast new-cast))
(assert (= old-vertical new-vertical))
(check-sat)
(pop)

; A real NumPy cast operates on packed bytes and leaves Pillow dimensions
; intact. An adapter can run callbacks that change the original shape.
(declare-const later-width Int)
(declare-const later-height Int)
(assert (and (> later-width 0) (> later-height 0)))
(assert (= (* width height) (* later-width later-height)))
(echo "Native casting with fixed image dimensions admits an early shape snapshot (unsat)")
(push)
(assert (and (= width later-width) (= height later-height)))
(assert (or (distinct width later-width) (distinct height later-height)))
(check-sat)
(pop)

(echo "A custom cast can change shape without changing pixel count (sat)")
(push)
(assert (= width 2))
(assert (= height 1))
(assert (distinct width later-width))
(check-sat)
(pop)

; The named-color table and a stateful Pillow factory can change the padding
; produced at the same geometry and with the same callable identities.
(declare-const measured-padding Int)
(declare-const current-padding Int)
(assert (and (<= 0 measured-padding 255) (<= 0 current-padding 255)))
(echo "The cached padding channel can differ after a named-color update (sat)")
(push)
(assert (= measured-padding 255))
(assert (= current-padding 128))
(assert (distinct measured-padding current-padding))
(check-sat)
(pop)

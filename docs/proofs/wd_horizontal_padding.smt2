; The original image is RGB, with full width of the padded square. Pixel
; interpolation and its rounding are opaque deterministic functions. The first
; axis of Pillow's ordinary square resize is horizontal. The vertical pass is
; applied to the identical row sequence after this obligation is checked.
(set-logic QF_AUFLIA)
(set-option :produce-models true)

(declare-sort Row 0)
(declare-fun horizontal (Row) Row)
(declare-const data (Array Int Row))
(declare-const white Row)
(declare-const width Int)
(declare-const height Int)
(declare-const size Int)
(declare-const index Int)

(define-fun offset () Int (div (- width height) 2))
(define-fun inside-band ((y Int)) Bool
  (and (<= offset y) (< y (+ offset height))))
(define-fun padded-row ((y Int)) Row
  (ite (inside-band y) (select data (- y offset)) white))
(define-fun split-row ((y Int)) Row
  (ite (inside-band y) (horizontal (select data (- y offset))) (horizontal white)))

(echo "Centering retains every image row inside the padded canvas (unsat)")
(push)
(assert (and (> height 0) (>= width height) (> size 0)))
(assert (and (<= 0 index) (< index height)))
(assert (not (and (<= 0 (+ index offset)) (< (+ index offset) width))))
(check-sat)
(pop)

(echo "Horizontal processing and padding with the processed white row commute (unsat)")
(push)
(assert (and (> height 0) (> width height) (<= 0 index) (< index width)))
(assert (distinct (horizontal (padded-row index)) (split-row index)))
(check-sat)
(pop)

(echo "The generic proof cannot replace the processed row with literal white (sat)")
(push)
(assert (and (> height 0) (> width height) (<= 0 index) (< index width)))
(assert (not (inside-band index)))
(assert (distinct (horizontal white) white))
(assert (distinct (split-row index) white))
(check-sat)
(get-value (width height index offset))
(pop)

; RGB native axes share the same one-dimensional coefficients and rounding.
; Model one channel of a constant input using that common operator.
(declare-fun resample-constant (Int Int Int Int) Int)
(define-fun white-sample ((i Int)) Int (resample-constant width size 255 i))
(define-fun former-background ((i Int)) Int (resample-constant width size (white-sample 0) i))
(assert (and (> width 0) (> size 0) (<= 0 index) (< index size)))
(echo "A measured all-white row also certifies the final vertical white background (unsat)")
(push)
(assert (= (white-sample 0) 255))
(assert (= (white-sample index) 255))
(assert (distinct (former-background index) 255))
(check-sat)
(pop)

(echo "Measuring just the first pixel would not certify the final background (sat)")
(push)
(assert (= (white-sample 0) 255))
(assert (= (white-sample index) 254))
(assert (distinct (former-background index) 255))
(check-sat)
(pop)

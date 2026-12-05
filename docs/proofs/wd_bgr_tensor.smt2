; Pillow RGB and raw BGR are row-major, with three consecutive channel bytes.
; The raw encoder performs the same channel permutation as NumPy reversing
; the last axis. Casting an unsigned byte to float32 preserves its value.
(set-logic QF_NIA)
(set-option :produce-models true)

(declare-const width Int)
(declare-const height Int)
(declare-const row Int)
(declare-const col Int)
(declare-const channel Int)
(declare-const pixel Int)

(assert (and (> width 0) (> height 0) (<= 0 row) (< row height)
             (<= 0 col) (< col width) (<= 0 channel) (< channel 3)))
(define-fun row-start () Int (* row width 3))
(define-fun reversed-rgb-index () Int (+ row-start (* col 3) (- 2 channel)))
(define-fun packed-source-index () Int (+ (* (+ (* row width) col) 3) (- 2 channel)))
(define-fun tensor-index () Int (+ (* (+ (* row width) col) 3) channel))

(echo "Both conversions read the same RGB byte for each BGR element (unsat)")
(push)
(assert (distinct reversed-rgb-index packed-source-index))
(check-sat)
(pop)

(echo "The singleton NHWC batch retains every packed element in bounds (unsat)")
(push)
(assert (or (< tensor-index 0) (>= tensor-index (* height width 3))))
(check-sat)
(pop)

(echo "Every unsigned channel fits exactly within binary32 integer precision (unsat)")
(push)
(assert (and (<= 0 pixel) (< pixel 256)))
(assert (> pixel 16777216))
(check-sat)
(pop)

(echo "Packing RGB without the swap reads a different channel (sat)")
(push)
(assert (= channel 0))
(assert (distinct tensor-index reversed-rgb-index))
(check-sat)
(get-value (row col channel tensor-index reversed-rgb-index))
(pop)

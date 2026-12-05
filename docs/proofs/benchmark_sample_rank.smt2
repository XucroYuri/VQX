; Nearest-rank p95 on an ascending copy of a nonempty sample list.
; The model uses exact arithmetic. The Python refactor retains the same
; floating-point formula and keeps the input list in measurement order.
(set-logic QF_LIA)
(set-option :produce-models true)

(declare-const configured Int)
(declare-const retained Int)
(define-fun rank ((length Int)) Int (div (+ (* 95 length) 99) 100))
(assert (and (> configured 0) (> retained 0)))

(echo "Nearest-rank p95 has a valid index for every nonempty sample list (unsat)")
(push)
(assert (or (< (rank retained) 1) (> (rank retained) retained)))
(check-sat)
(pop)

(echo "When every post-warmup repeat records a sample, both formulas choose the same rank (unsat)")
(push)
(assert (= configured retained))
(assert (distinct (rank configured) (rank retained)))
(check-sat)
(pop)

(echo "If a repeat is dropped, the requested count can select a different rank (sat)")
(push)
(assert (= configured 21))
(assert (= retained 20))
(assert (distinct (rank configured) (rank retained)))
(check-sat)
(get-value ((rank configured) (rank retained)))
(pop)

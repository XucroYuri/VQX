; Consider only the live file-content byte buffers around a retry. Delayed
; collection or an external reference can keep a buffer alive. Production
; read_bytes returns exact built-in bytes and the mismatch path releases its
; own last reference before the next read. Measured tracemalloc uses CPython.
(set-logic QF_LIA)
(declare-const previous-size Int)
(declare-const next-size Int)
(assert (and (> previous-size 0) (> next-size 0)))
(define-fun overlap () Int (+ previous-size next-size))
(define-fun released () Int (ite (> previous-size next-size) previous-size next-size))

(echo "Holding a mismatched source throughout the next read can exceed both individual lengths (unsat)")
(push)
(assert (<= overlap released))
(check-sat)
(pop)

(echo "For equal length sources, releasing before retry halves the peak live file bytes (unsat)")
(push)
(assert (= previous-size next-size))
(assert (distinct overlap (* 2 released)))
(check-sat)
(pop)

(echo "Unequal source lengths need not give an exact 2x ratio (sat)")
(push)
(assert (> next-size previous-size))
(assert (distinct overlap (* 2 released)))
(check-sat)
(pop)

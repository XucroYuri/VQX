; A nonempty, nonblank report line reaches the decoder. A leading BOM is a
; separate error at column zero. The whitespace match is the original one.
(set-logic QF_SLIA)
(declare-const line String)
(declare-const whitespace-end Int)
(assert (> (str.len line) 0))
(define-fun bom () String (str.from_code 65279))
(define-fun old-start () Int
  (ite (str.prefixof "{" line) 0 (ite (str.prefixof bom line) (- 1) whitespace-end)))
(define-fun current-start () Int
  (ite (= (str.at line 0) bom) (- 1) (ite (= (str.at line 0) "{") 0 whitespace-end)))
(echo "A single codepoint dispatch has the same BOM error or decode index (unsat)")
(push)
(assert (distinct old-start current-start))
(check-sat)
(pop)

(echo "Ignoring the leading BOM loses the distinct column-zero diagnostic (sat)")
(push)
(assert (= line (str.++ bom "{}")))
(assert (>= whitespace-end 0))
(assert (distinct old-start whitespace-end))
(check-sat)
(pop)

; Projection of catalog visibility onto a single expected checkpoint table.
; A committed hit is cached; missing it leads to a second fresh probe.
(declare-const exists-first Bool)
(declare-const exists-second Bool)
(declare-const authorizer-second Bool)
(define-fun read-result () Int
  (ite exists-first 1 (ite authorizer-second (ite exists-second 1 0) (- 1))))
(define-fun first-only () Int (ite exists-first 1 0))
(echo "A committed schema cache removes the second probe on the positive path (unsat)")
(push)
(assert exists-first)
(assert (distinct read-result first-only))
(check-sat)
(pop)

(echo "A peer can commit a checkpoint after the first absent probe (sat)")
(push)
(assert (not exists-first))
(assert exists-second)
(assert authorizer-second)
(assert (distinct read-result first-only))
(check-sat)
(pop)

(echo "An authorizer can reject the later probe (sat)")
(push)
(assert (not exists-first))
(assert (not authorizer-second))
(assert (distinct read-result first-only))
(check-sat)
(pop)

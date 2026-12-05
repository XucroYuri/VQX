; Score fragments contain the result of Python's ordinary numeric formatting.
; The signal order is fixed by Observation/v1 and independent of JSON key order.
(set-logic QF_SLIA)
(declare-const hands String)
(declare-const anatomy String)
(declare-const watermark String)
(define-fun original-detail () String
  (str.++ (str.++ "bad_hands=" hands) "  " (str.++ "bad_anatomy=" anatomy) "  " (str.++ "watermark=" watermark)))
(define-fun literal-detail () String
  (str.++ "bad_hands=" hands "  bad_anatomy=" anatomy "  watermark=" watermark))
(echo "Direct display formatting preserves field text and separators (unsat)")
(push)
(assert (distinct original-detail literal-detail))
(check-sat)
(pop)

(echo "Formatting in JSON insertion order can place watermark first (sat)")
(push)
(assert (= hands "-0.0"))
(assert (= anatomy "0"))
(assert (= watermark "1.0"))
(assert (distinct literal-detail (str.++ "watermark=" watermark "  bad_hands=" hands "  bad_anatomy=" anatomy)))
(check-sat)
(pop)

; Model independent allocations owned by the reader at each phase. These
; obligations describe live Python allocations, not resident process memory.
(declare-const raw Int)
(declare-const complete-display Int)
(declare-const rows-of-display Int)
(declare-const previous-decoded Int)
(declare-const incoming-decode Int)
(assert (and (>= raw 0) (>= complete-display 0) (>= rows-of-display 0)
             (>= previous-decoded 0) (>= incoming-decode 0)))
(echo "Dropping display lines before joining raw text reduces overlapping live bytes (unsat)")
(push)
(assert (> rows-of-display 0))
(assert (>= (+ raw complete-display) (+ raw complete-display rows-of-display)))
(check-sat)
(pop)

(echo "Releasing the previous record before decoding prevents overlap of independent trees (unsat)")
(push)
(assert (> previous-decoded 0))
(assert (>= incoming-decode (+ incoming-decode previous-decoded)))
(check-sat)
(pop)

; A decoded checkpoint owns its logical value independently of the previous
; native TEXT or BLOB. The raw input is only needed through the decoder call.
(declare-const previous-payload Int)
(declare-const next-payload Int)
(declare-const decoded-results Int)
(assert (and (> previous-payload 0) (>= next-payload 0) (>= decoded-results 0)))
(echo "Dropping a native checkpoint input removes its overlap with the next fetch (unsat)")
(push)
(assert (>= (+ next-payload decoded-results) (+ previous-payload next-payload decoded-results)))
(check-sat)
(pop)

; An injected WD result mapping can provide an ephemeral score dictionary.
; A subsequent validation can observe whether a publisher still owns it.
(declare-const prior-has-ephemeral-scores Bool)
(declare-const callback-observes-score Bool)
(echo "Dropping the preceding WD value local can change a later callback (sat)")
(push)
(assert prior-has-ephemeral-scores)
(assert (= callback-observes-score prior-has-ephemeral-scores))
(assert (distinct callback-observes-score false))
(check-sat)
(pop)

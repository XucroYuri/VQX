; A snapshot is the ordered asset, resolved root and source tuples together
; with the detector settings used to compute the Job/v1 identifier.
; File topology and settings are stable during processing of that snapshot.
(set-logic QF_UF)
(set-option :produce-models true)

(declare-sort Snapshot 0)
(declare-sort BatchID 0)
(declare-fun batch-id (Snapshot) BatchID)
(declare-const before-detection Snapshot)
(declare-const detecting Snapshot)
(declare-const later-file Snapshot)
(declare-const requested BatchID)
(declare-const preflight-passed Bool)
(declare-const writable-state-open Bool)
(declare-const published Bool)

(define-fun separate-precheck () Bool (= requested (batch-id before-detection)))
(define-fun detected-batch () BatchID (batch-id detecting))
(define-fun bound-precheck () Bool (= requested detected-batch))
(define-fun may-open-state () Bool (and preflight-passed bound-precheck))

(echo "A separate precheck can validate a different manifest from the one detected (sat)")
(push)
(assert (and separate-precheck preflight-passed))
(assert (distinct requested detected-batch))
(check-sat)
(pop)

(assert (=> writable-state-open may-open-state))
(assert (=> published writable-state-open))

(echo "A bound detection cannot publish with a key other than the requested key (unsat)")
(push)
(assert published)
(assert (distinct requested detected-batch))
(check-sat)
(pop)

(echo "A mismatch cannot open writable state, including for recovery (unsat)")
(push)
(assert (distinct requested detected-batch))
(assert (or writable-state-open published))
(check-sat)
(pop)

(echo "Replacing the file after the check leaves the verified in-memory snapshot usable (sat)")
(push)
(assert (distinct requested (batch-id later-file)))
(assert published)
(check-sat)
(pop)

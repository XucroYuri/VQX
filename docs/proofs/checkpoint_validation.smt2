; Abstract the cache validation protocol for one arbitrary manifest asset.
; A result is a nonnegative integer encoding an opaque value/source pair.
; Validity is an uninterpreted predicate: no assumption is made that SQLite
; contents or a competing writer are valid. Integer identity represents an
; immutable result value, not a mutable row object.
(set-logic QF_UFLIA)
(set-option :produce-models true)

(declare-fun valid (Int) Bool)
(declare-const snapshot Int)
(declare-const winner Int)
(declare-const candidate Int)
(declare-const had-miss Bool)
(declare-const snapshot-has-value Bool)
(declare-const validated-after-read Bool)
(declare-const emitted Int)

; A refreshed mapping is checked at publication. A cache hit without misses
; reuses the identical, previously validated immutable mapping.
(define-fun allowed-to-publish () Bool
  (and (= emitted winner)
       (ite had-miss
            (and validated-after-read (valid winner))
            (and snapshot-has-value (valid snapshot) (= winner snapshot)))))

(echo "A validated full-hit snapshot stays valid when published unchanged (unsat)")
(push)
(assert allowed-to-publish)
(assert (not had-miss))
(assert (not (valid emitted)))
(check-sat)
(pop)

(echo "A refreshed concurrent winner must be validated before publication (unsat)")
(push)
(assert allowed-to-publish)
(assert had-miss)
(assert (not (valid emitted)))
(check-sat)
(pop)

(echo "Initial valid data does not establish a refreshed winner's validity (sat)")
(push)
(assert had-miss)
(assert snapshot-has-value)
(assert (valid snapshot))
(assert (distinct candidate snapshot))
(assert (= winner candidate))
(assert (= emitted winner))
(assert (not (valid emitted)))
(check-sat)
(get-value (snapshot winner emitted (valid snapshot) (valid emitted)))
(pop)

(echo "A valid source index alone does not prove integer dimensions (sat)")
(push)
(declare-const source-index-valid Bool)
(declare-const width-integer Bool)
(declare-const height-integer Bool)
(assert source-index-valid)
(assert (or (not width-integer) (not height-integer)))
(check-sat)
(get-value (source-index-valid width-integer height-integer))
(pop)

; The old snapshot is used for full hits only. During a miss, possible
; shared storage and the last loop-local row are excluded from bytes that
; can be released with the old mapping. Compare the two snapshot phases.
(declare-const initial-bytes Int)
(declare-const new-bytes Int)
(declare-const retained-bytes Int)
(assert (and (> initial-bytes 0) (> new-bytes 0)
             (<= 0 retained-bytes) (< retained-bytes initial-bytes)))
(define-fun simultaneous-peak () Int (+ initial-bytes new-bytes))
(define-fun sequential-peak () Int
  (ite (> initial-bytes (+ retained-bytes new-bytes)) initial-bytes (+ retained-bytes new-bytes)))

(echo "Releasing an obsolete mapping before refresh lowers exclusive live bytes (unsat)")
(push)
(assert had-miss)
(assert (>= sequential-peak simultaneous-peak))
(check-sat)
(pop)

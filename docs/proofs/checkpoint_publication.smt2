; Verification by induction, projected onto an arbitrary (batch, asset) key.
; 0 means no committed success, or a report without a success for this key.
; Any nonzero integer represents an opaque successful value and source index.
; Application calls use an immutable batch, one SQLite database, and the same
; atomic report path. A crash leaves a step either committed or unapplied.
(set-logic QF_LIA)
(set-option :produce-models true)

(define-fun consistent ((published Int) (committed Int)) Bool
  (or (= published 0) (= published committed)))

(define-fun checkpoint ((committed Int) (candidate Int)) Int
  (ite (= committed 0) candidate committed))

(declare-const committed Int)
(declare-const candidate Int)
(declare-const published Int)
(declare-const snapshot Int)

(echo "Empty database and report satisfy consistency (unsat)")
(push)
(assert (not (consistent 0 0)))
(check-sat)
(pop)

(echo "A checkpoint retains published successes and the first committed value (unsat)")
(push)
(assert (consistent published committed))
(assert (distinct candidate 0))
(define-fun next_committed () Int (checkpoint committed candidate))
(assert (not (and (consistent published next_committed)
                  (distinct next_committed 0)
                  (or (= committed 0) (= next_committed committed)))))
(check-sat)
(pop)

(echo "An error-path publication reconciled under the write lock cannot regress (unsat)")
(push)
(assert (consistent published committed))
; A report built under the writer lock uses the unchanged committed snapshot.
(assert (= snapshot committed))
(assert (not (and (consistent snapshot committed)
                  (consistent published snapshot))))
(check-sat)
(pop)

(echo "A hit read before publication remains valid across an intervening commit (unsat)")
(push)
(assert (distinct snapshot 0))
(assert (distinct candidate 0))
; Preservation of a nonzero value by an arbitrary sequence of commits follows
; by induction from this one-step obligation. The hit is local to its key.
(assert (distinct snapshot (checkpoint snapshot candidate)))
(check-sat)
(pop)

(echo "Publishing hits without a write lock cannot regress (unsat)")
(push)
(assert (consistent published committed))
(assert (distinct snapshot 0))
(assert (= snapshot committed))
(assert (not (and (consistent snapshot committed)
                  (consistent published snapshot))))
(check-sat)
(pop)

(echo "An unlocked stale error can overwrite another worker's success (sat)")
(push)
(assert (= snapshot 0))
(assert (distinct candidate 0))
(assert (= committed (checkpoint snapshot candidate)))
(assert (= published committed))
(assert (not (consistent published snapshot)))
(check-sat)
(get-value (snapshot candidate committed published))
(pop)

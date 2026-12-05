; Two slots model least-to-most recent scoped parents. On a miss, a touch
; evicts the oldest. A protected plain leaf may still touch its parent even
; though protected destination comparisons require fresh full resolution.
(set-logic QF_AUFLIA)
(declare-const parent-a Int)
(declare-const parent-b Int)
(declare-const protected-parent Int)
(declare-const slots (Array Int Int))
(declare-const skip-protected-touch Bool)
(declare-const cached-scope Bool)
(declare-const current-scope Bool)
(assert (distinct parent-a parent-b protected-parent))
(assert (= (select slots 0) parent-a))
(assert (= (select slots 1) parent-b))

(define-fun after () (Array Int Int)
  (ite skip-protected-touch slots
       (store (store slots 0 (select slots 1)) 1 protected-parent)))
(define-fun cache-hit-a () Bool
  (or (= parent-a (select after 0)) (= parent-a (select after 1))))
(define-fun used-scope () Bool (ite cache-hit-a cached-scope current-scope))

(echo "A miss on the protected parent evicts the oldest cached parent (unsat)")
(push)
(assert (not skip-protected-touch))
(assert cache-hit-a)
(check-sat)
(pop)

(echo "Skipping that touch can preserve a stale in-scope answer (sat)")
(push)
(assert skip-protected-touch)
(assert cached-scope)
(assert (not current-scope))
(assert used-scope)
(check-sat)
(pop)

(echo "Resolving the now-outside parent after eviction rejects the stale acceptance (unsat)")
(push)
(assert (not skip-protected-touch))
(assert (not current-scope))
(assert used-scope)
(check-sat)
(pop)

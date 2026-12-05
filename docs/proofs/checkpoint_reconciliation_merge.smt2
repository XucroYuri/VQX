; Projection onto an arbitrary asset in the ordered manifest. A freshly
; read success and a local diagnostic are opaque values. Only presence and
; lookup matter. A private native dictionary may be mutated in either order
; as long as the success has precedence and the publish order is independent.
(set-logic QF_LIA)
(declare-const has-success Bool)
(declare-const has-error Bool)
(declare-const success Int)
(declare-const diagnostic Int)
(declare-const missing Int)
(define-fun old-lookup () Int
  (ite has-success success (ite has-error diagnostic missing)))
(define-fun sparse-lookup () Int
  (ite (and has-error (not has-success)) diagnostic (ite has-success success missing)))

(echo "Defaulting missing keys in the success snapshot preserves every lookup (unsat)")
(push)
(assert (distinct old-lookup sparse-lookup))
(check-sat)
(pop)

(echo "Overwriting a committed value with a local error can regress a report (sat)")
(push)
(assert has-success)
(assert has-error)
(assert (distinct success diagnostic))
(assert (distinct old-lookup (ite has-error diagnostic (ite has-success success missing))))
(check-sat)
(pop)

; Insertion order need not agree between the maps. Publication applies the
; verified lookup function to each asset from the same manifest sequence.
(declare-const first-asset Int)
(declare-const second-asset Int)
(declare-const sparse-first Int)
(declare-const sparse-second Int)
(assert (distinct first-asset second-asset))
(assert (= sparse-first second-asset))
(assert (= sparse-second first-asset))
(echo "Iterating the reconciled map instead of the manifest can reorder records (sat)")
(push)
(assert (distinct sparse-first first-asset))
(check-sat)
(pop)

; Convert explicit miss tracking to a sentinel. Any completed evaluation
; returned a diagnostic or an insertable value (represented by a nonzero code).
(define-fun loop-invariant ((had-miss Bool) (visited Bool) (last-result Int)) Bool
  (and (= (= last-result 0) (not had-miss)) (=> had-miss visited)))
(declare-const had-miss Bool)
(declare-const visited Bool)
(declare-const last-result Int)
(declare-const hit Bool)
(declare-const evaluated Int)
(define-fun next-had-miss () Bool (or had-miss (not hit)))
(define-fun next-last-result () Int (ite hit last-result evaluated))

(echo "The cache loop begins without visits, misses or a last result (unsat)")
(push)
(assert (not (loop-invariant false false 0)))
(check-sat)
(pop)

(echo "A checked hit or completed evaluation preserves the sentinel invariant (unsat)")
(push)
(assert (loop-invariant had-miss visited last-result))
(assert (=> (not hit) (distinct evaluated 0)))
(assert (not (loop-invariant next-had-miss true next-last-result)))
(check-sat)
(pop)

(echo "Every path to the refresh has assigned the previous saved reference (unsat)")
(push)
(assert (loop-invariant had-miss visited last-result))
(assert (distinct last-result 0))
(assert (not visited))
(check-sat)
(pop)

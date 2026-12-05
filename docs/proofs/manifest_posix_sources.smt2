; The input is a nonempty POSIX string without NUL. Path's anchor is nonempty
; iff the first slash-delimited component is empty, including double slash.
; Components: 0 = empty, 1 = '.', 2 = '..', 3 = any other literal.
; The abstraction records whether a normalized path retains a component and
; whether it retains a parent marker. Source spelling remains unchanged on wire.
(set-logic QF_LIA)
(set-option :produce-models true)

(define-fun kept-by-path ((component Int)) Bool
  (or (= component 2) (= component 3)))
(define-fun present-in-split ((component Int)) Bool
  (and (distinct component 0) (distinct component 1)))
(define-fun accepted ((anchored Bool) (nonempty Bool) (parent-marker Bool)) Bool
  (and (not anchored) nonempty (not parent-marker)))

(declare-const component Int)
(declare-const old-nonempty Bool)
(declare-const old-parent Bool)
(declare-const new-nonempty Bool)
(declare-const new-parent Bool)
(declare-const old-anchor Bool)
(declare-const first-component-empty Bool)
(define-fun equal-summaries () Bool
  (and (= old-nonempty new-nonempty) (= old-parent new-parent)))

(echo "Empty component prefix has equal summaries (unsat)")
(push)
(assert (not (or old-nonempty old-parent)))
(assert (not (or new-nonempty new-parent)))
(assert (not equal-summaries))
(check-sat)
(pop)

(echo "Adding a component preserves equal summaries (unsat)")
(push)
(assert (and (<= 0 component) (<= component 3)))
(assert equal-summaries)
(assert (not (and (= (or old-nonempty (kept-by-path component))
                     (or new-nonempty (present-in-split component)))
                  (= (or old-parent (and (kept-by-path component) (= component 2)))
                     (or new-parent (= component 2))))))
(check-sat)
(pop)

(echo "Equal summaries and anchor decisions accept the same sources (unsat)")
(push)
(assert equal-summaries)
(assert (= old-anchor first-component-empty))
(assert (distinct (accepted old-anchor old-nonempty old-parent)
                  (accepted first-component-empty new-nonempty new-parent)))
(check-sat)
(pop)

(echo "Counting empty and dot components agrees with testing for a retained component (unsat)")
(push)
(declare-const length Int)
(declare-const discarded Int)
(assert (and (>= discarded 0) (<= discarded length) (<= 0 component) (<= component 3)))
(define-fun next-discarded () Int (+ discarded (ite (present-in-split component) 0 1)))
(assert (distinct (> (+ length 1) next-discarded)
                  (or (> length discarded) (present-in-split component))))
(check-sat)
(pop)

(echo "Checking only a relative anchor and absence of '..' accepts '.' (sat)")
(push)
(assert (= component 1))
(assert (not old-anchor))
(assert (= old-nonempty (kept-by-path component)))
(assert (= old-parent (= component 2)))
(assert (and (not old-anchor) (not old-parent)
             (not (accepted old-anchor old-nonempty old-parent))))
(check-sat)
(get-value (component old-anchor old-nonempty old-parent))
(pop)

; An ordinary first character (neither '.' nor '/') establishes component 3.
; A later '..' component necessarily begins immediately after a slash.
(declare-const slash-dot-dot Bool)
(declare-const later-parent Bool)
(assert (=> later-parent slash-dot-dot))
(echo "An ordinary first component and absence of slash-dot-dot imply relative source validity (unsat)")
(push)
(assert (= component 3))
(assert (not slash-dot-dot))
(assert (not (accepted (= component 0) (kept-by-path component)
                       (or (= component 2) later-parent))))
(check-sat)
(pop)

(echo "An ordinary first component can still be followed by a forbidden parent (sat)")
(push)
(assert (= component 3))
(assert later-parent)
(assert (not (accepted (= component 0) (kept-by-path component) later-parent)))
(check-sat)
(pop)

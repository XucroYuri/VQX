; POSIX destinations are modeled as a pair (resolved parent, literal leaf).
; For scope checks, paths have a trailing component separator, so a string
; prefix coincides with a path component prefix. The filesystem premise is
; that a successful lstat of a non-symlink leaf fixes the literal basename.
(set-logic QF_S)
(set-option :produce-models true)

(declare-const parent String)
(declare-const leaf String)
(declare-const scope String)
(declare-const protected-parent String)
(declare-const protected-leaf String)
(declare-const scoped Bool)
(declare-const plain-leaf Bool)

(define-fun child () String (str.++ parent leaf "/"))
(define-fun aliases-protected () Bool
  (and (= parent protected-parent) (= leaf protected-leaf)))
(define-fun accepted () Bool
  (and (not aliases-protected) (or (not scoped) (str.prefixof scope child))))
(define-fun fast-accept () Bool
  (and plain-leaf (distinct leaf protected-leaf)
       (or (not scoped) (str.prefixof scope parent))))

(echo "An allowed parent and an unprotected plain leaf imply the full checks (unsat)")
(push)
(assert fast-accept)
(assert (not accepted))
(check-sat)
(pop)

(echo "An out-of-scope parent can have a child equal to the scope root (sat)")
(push)
(assert scoped)
(assert (= parent "/repo/"))
(assert (= leaf "images"))
(assert (= scope "/repo/images/"))
(assert (not (str.prefixof scope parent)))
(assert accepted)
(check-sat)
(get-value (parent child scope))
(pop)

(echo "Removing the separator from scope admits sibling directories (sat)")
(push)
(assert (= scope "/repo/images/"))
(assert (= parent "/repo/images-outside/"))
(assert (= leaf "tile.png"))
(assert (str.prefixof "/repo/images" child))
(assert (not (str.prefixof scope child)))
(check-sat)
(get-value (child scope))
(pop)

; With a retargetable directory link, the cached parent and the parent of
; the current protected leaf can diverge between successive manifest entries.
(declare-const cached-parent String)
(define-fun cached-alias () Bool (and (= cached-parent protected-parent) (= leaf protected-leaf)))
(echo "A cached parent can miss a protected alias after a directory link changes (sat)")
(push)
(assert (= cached-parent "/repo/images/"))
(assert (= parent "/repo/outside/"))
(assert (= protected-parent parent))
(assert (= protected-leaf leaf))
(assert (not cached-alias))
(assert aliases-protected)
(check-sat)
(pop)

(echo "A resolved protected alias is rejected independently of the old parent cache (unsat)")
(push)
(assert aliases-protected)
(assert accepted)
(check-sat)
(pop)

; The helper receives the base string already obtained from pathlib. The
; native flat branch neither parses components in that base nor follows links.
(set-logic QF_S)
(declare-const base String)
(declare-const name String)
(assert (not (str.contains name "/")))
(define-fun needs-separator () Bool (and (distinct base "") (not (str.suffixof "/" base))))
(define-fun old-prefix () String (ite needs-separator (str.++ base "/") base))
(define-fun old-path () String (str.++ old-prefix name))
(define-fun new-path () String (ite needs-separator (str.++ base "/" name) (str.++ base name)))
(echo "Direct joining gives the same spelling for every native flat source (unsat)")
(push)
(assert (distinct old-path new-path))
(check-sat)
(pop)

; A no-match rpartition returns empty prefix, empty separator, full input.
(define-fun old-subdirectory () String "")
(define-fun old-parent () String (ite (= old-subdirectory "") base (str.++ old-prefix old-subdirectory)))
(define-fun old-leaf () String name)
(echo "The unchanged base and full name preserve parent and leaf arguments (unsat)")
(push)
(assert (or (distinct old-parent base) (distinct old-leaf name)))
(check-sat)
(pop)

(echo "Adding a separator to a double-slash base changes the source path (sat)")
(push)
(assert (= base "//"))
(assert (= name "photo.png"))
(assert (distinct new-path (str.++ base "/" name)))
(check-sat)
(pop)

; Drop the native-string precondition and a custom rpartition can produce a
; different parent or leaf without changing the name passed to lstat.
(declare-const overridden-leaf String)
(echo "A custom split can change protection-name matching (sat)")
(push)
(assert (= overridden-leaf "observations.jsonl"))
(assert (= name "photo.png"))
(assert (distinct overridden-leaf name))
(check-sat)
(pop)

; Model a canonical POSIX Path as a sequence of literal components and a
; leading-slash count of 0, 1 or 2. A Path has a trailing slash only when it
; contains no components and is anchored. Source validation and normalization
; produce a nonempty unanchored sequence of literal components.
(set-logic QF_AUFLIA)
(declare-const base-size Int)
(declare-const subdirectory-size Int)
(declare-const root-slashes Int)
(declare-const base (Array Int Int))
(declare-const subdirectory (Array Int Int))
(declare-const leaf Int)
(declare-const index Int)
(assert (and (>= base-size 0) (>= subdirectory-size 0)
             (<= 0 root-slashes) (<= root-slashes 2)))
(define-fun native-separator () Int
  (ite (or (and (= base-size 0) (= root-slashes 0))
           (and (= base-size 0) (> root-slashes 0))) 0 1))
(define-fun prefix-separator () Int (ite (> base-size 0) 1 0))
(define-fun combined-size () Int (+ base-size subdirectory-size 1))
(define-fun old-combined ((i Int)) Int
  (ite (< i base-size) (select base i)
       (ite (< i (- combined-size 1)) (select subdirectory (- i base-size)) leaf)))
(define-fun new-parent ((i Int)) Int
  (ite (< i base-size) (select base i) (select subdirectory (- i base-size))))
(define-fun new-parent-size () Int (+ base-size subdirectory-size))
(define-fun new-combined ((i Int)) Int
  (ite (< i new-parent-size) (new-parent i) leaf))

(echo "A canonical base comparison preserves separator placement and the joined sequence (unsat)")
(push)
(assert (and (<= 0 index) (< index combined-size)))
(assert (or (distinct native-separator prefix-separator)
            (distinct (old-combined index) (new-combined index))))
(check-sat)
(pop)

(echo "Removing the joined leaf agrees with joining the relative parent alone (unsat)")
(push)
(assert (or (distinct (- combined-size 1) new-parent-size)
            (distinct (old-combined (- combined-size 1)) leaf)
            (and (<= 0 index) (< index new-parent-size)
                 (distinct (old-combined index) (new-parent index)))))
(check-sat)
(pop)

(echo "Always appending a slash can turn the native double-slash anchor into three slashes (sat)")
(push)
(assert (= base-size 0))
(assert (= root-slashes 2))
(assert (distinct root-slashes (+ root-slashes 1)))
(check-sat)
(pop)

(echo "Stripping the native slash-only parent loses its anchor (sat)")
(push)
(assert (= base-size 0))
(assert (= subdirectory-size 0))
(assert (= root-slashes 1))
(assert (distinct root-slashes 0))
(check-sat)
(pop)

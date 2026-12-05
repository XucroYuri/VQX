; Project a POSIX path into its slash-delimited components. An empty component
; is 0, '.' is 1, '..' is 2, and an arbitrary literal is encoded by an integer
; greater than 2. Validation first establishes an unanchored, nonempty path
; with no NUL or parent component. Identical retained components give identical
; POSIX source spellings, and adjoining the same scan root preserves equality.
(set-logic QF_AUFLIA)
(set-option :produce-models true)

(declare-const old-body (Array Int Int))
(declare-const new-body (Array Int Int))
(declare-const length Int)
(declare-const token Int)
(declare-const index Int)

(define-fun old-keeps ((part Int)) Bool (> part 2))
(define-fun new-keeps ((part Int)) Bool (and (distinct part 0) (distinct part 1)))

(echo "Allowed components advance both canonical lengths equally (unsat)")
(push)
(assert (and (<= 0 token) (distinct token 2)))
(assert (distinct (+ length (ite (old-keeps token) 1 0))
                  (+ length (ite (new-keeps token) 1 0))))
(check-sat)
(pop)

(echo "The same canonical prefix and appended literal survive each step (unsat)")
(push)
(assert (and (<= 0 token) (distinct token 2) (<= 0 index)))
(assert (< index (+ length (ite (old-keeps token) 1 0))))
(assert (=> (< index length) (= (select old-body index) (select new-body index))))
(assert (distinct (select (ite (old-keeps token) (store old-body length token) old-body) index)
                  (select (ite (new-keeps token) (store new-body length token) new-body) index)))
(check-sat)
(pop)

(echo "Normalizing before validation hides a forbidden parent marker (sat)")
(push)
(declare-const dir Int)
(declare-const parent Int)
(declare-const leaf Int)
(assert (and (> dir 2) (= parent 2) (> leaf 2)))
; The native normalization of [dir, '..', leaf] first pushes dir, then pops
; it for the parent component. It retains only leaf, which looks acceptable.
(define-fun before-parent () Int (+ 0 (ite (new-keeps dir) 1 0)))
(define-fun after-parent () Int (- before-parent 1))
(assert (= after-parent 0))
(assert (distinct leaf 2))
(check-sat)
(get-value (dir parent leaf after-parent))
(pop)

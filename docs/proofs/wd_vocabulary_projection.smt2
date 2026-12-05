; A CSV parser has supplied a nonblank record and its header. Index -1
; represents the absence of a name column, rather than a negative Python index.
(set-logic QF_AUFLIA)
(declare-sort Cell 0)
(declare-const missing Cell)
(declare-const values (Array Int Cell))
(declare-const length Int)
(assert (>= length 0))
(define-fun field ((index Int)) Cell
  (ite (and (>= index 0) (< index length)) (select values index) missing))

; Process the next header column. DictReader overwrites the existing name
; value even when that column is missing in the row and uses the default None.
(declare-const previous Int)
(declare-const index Int)
(declare-const is-name Bool)
(assert (and (>= previous (- 1)) (>= index 0) (< previous index)))
(define-fun written () Cell (ite is-name (field index) (field previous)))
(define-fun selected () Int (ite is-name (ite (> index previous) index previous) previous))

(echo "Selecting the greatest name index preserves the accumulated projection (unsat)")
(push)
(assert (distinct (field selected) written))
(check-sat)
(pop)

(echo "A short row can lose an earlier populated name when a later duplicate wins (sat)")
(push)
(assert (= previous 0))
(assert (= index 1))
(assert (= length 1))
(assert is-name)
(assert (distinct (select values previous) missing))
(assert (distinct (field previous) written))
(check-sat)
(pop)

(echo "No name column and an extra cell do not supply a label (unsat)")
(push)
(assert (= previous (- 1)))
(assert (not is-name))
(assert (> length 0))
(assert (distinct written missing))
(check-sat)
(pop)

; Parser errors can occur in any field, including columns that projection
; discards. The parser must reach the final record before label validation.
(declare-const label-ok Bool)
(declare-const later-csv-error Bool)
(define-fun eager-error () Int (ite later-csv-error 1 (ite label-ok 0 2)))
(define-fun shortcut-error () Int (ite label-ok (ite later-csv-error 1 0) 2))
(echo "Validating a projection before consuming the rest of the CSV can change its error (sat)")
(push)
(assert (not label-ok))
(assert later-csv-error)
(assert (distinct shortcut-error eager-error))
(check-sat)
(pop)

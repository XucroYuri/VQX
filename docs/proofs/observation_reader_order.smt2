; A JSONL record is processed before the next record. Abstract parser and
; observation schema errors by the line numbers where they occur. A limit
; above all existing line numbers denotes absence of that failure class.
(set-logic QF_LIA)
(declare-const line-limit Int)
(declare-const utf8-error Int)
(declare-const json-error Int)
(declare-const schema-error Int)
(assert (and (> line-limit 1)
             (<= 1 utf8-error) (<= utf8-error line-limit)
             (<= 1 json-error) (<= json-error line-limit)
             (<= 1 schema-error) (<= schema-error line-limit)))
(define-fun min-line ((a Int) (b Int)) Int (ite (< a b) a b))
(define-fun first-invalid () Int (min-line utf8-error (min-line json-error schema-error)))
(define-fun read-one-line-at-a-time () Int
  (ite (<= utf8-error (min-line json-error schema-error)) utf8-error (min-line json-error schema-error)))

(echo "The stream reports the earliest invalid record (unsat)")
(push)
(assert (distinct first-invalid read-one-line-at-a-time))
(check-sat)
(pop)

(echo "Decoding all bytes first can hide a preceding JSON error (sat)")
(push)
(assert (< json-error utf8-error line-limit))
(assert (= schema-error line-limit))
(assert (distinct read-one-line-at-a-time utf8-error))
(check-sat)
(pop)

; A successfully parsed ignored field is still subject to the Python JSON
; integer conversion limit. Use the same token in both configurations.
(declare-const integer-digits Int)
(declare-const old-digit-limit Int)
(declare-const new-digit-limit Int)
(define-fun allowed ((limit Int)) Bool (or (= limit 0) (<= integer-digits limit)))
(echo "A content-only result cache can conceal a newly invalid ignored integer (sat)")
(push)
(assert (= integer-digits 700))
(assert (= old-digit-limit 0))
(assert (= new-digit-limit 640))
(assert (allowed old-digit-limit))
(assert (not (allowed new-digit-limit)))
(check-sat)
(pop)

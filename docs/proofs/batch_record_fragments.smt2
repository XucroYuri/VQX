; A JSON array encoder serializes its elements with the same escaping whether
; they are rendered individually or as elements of a compact outer array.
; Treat each already-encoded fragment as an arbitrary string: escaping rules,
; including control characters and Unicode, belong to the common encoder.
(set-logic QF_S)
(set-option :produce-models true)

(declare-const asset-json String)
(declare-const root-json String)
(declare-const sources-json String)

(define-fun baseline () String
  (str.++ "[" asset-json "," root-json "," sources-json "]"))
(define-fun optimized () String
  (str.++ "[" (str.++ asset-json ",") root-json (str.++ "," sources-json) "]"))

(echo "Reusing an encoded root preserves the exact compact JSON record (unsat)")
(push)
(assert (distinct baseline optimized))
(check-sat)
(pop)

(echo "Omitting element separators changes some records (sat)")
(push)
(define-fun unseparated () String
  (str.++ "[" asset-json root-json sources-json "]"))
(assert (= asset-json """sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"""))
(assert (= root-json """/images"""))
(assert (= sources-json "[""tile.png""]"))
(assert (distinct baseline unseparated))
(check-sat)
(get-value (asset-json root-json sources-json baseline unseparated))
(pop)

; The compact encoder uses the same ASCII JSON escaping for a string in an
; array as for a standalone scalar. A one-element array adds just its brackets.
(declare-const source-json String)
(define-fun singleton () String (str.++ "[" source-json "]"))
(define-fun singleton-record () String
  (str.++ "[" asset-json "," root-json "," singleton "]"))
(echo "Encoding the only source and adding array brackets produces the same record (unsat)")
(push)
(assert (= sources-json singleton))
(assert (distinct baseline singleton-record))
(check-sat)
(pop)

; A joined array starts with its first quoted scalar and appends exactly
; one comma and the next quoted scalar per element. Inductive step assumes
; both encoders have already produced `prefix` for the nonempty prefix.
(declare-const prefix String)
(declare-const next-source-json String)
(define-fun appended () String (str.++ prefix "," next-source-json))
(echo "Appending a quoted source preserves compact JSON array framing (unsat)")
(push)
(assert (distinct (str.++ "[" prefix "," next-source-json "]") (str.++ "[" appended "]")))
(check-sat)
(pop)

(echo "Replacing a one-element sources array with its scalar changes the record (sat)")
(push)
(assert (= sources-json singleton))
(assert (= source-json """photo.png"""))
(assert (distinct baseline (str.++ "[" asset-json "," root-json "," source-json "]")))
(check-sat)
(pop)

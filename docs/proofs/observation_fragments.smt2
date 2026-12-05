; The pieces are already escaped by the same JSON string encoder. This proves
; literal field order and bracketing, not JSON escaping or integer conversion.
(set-logic QF_S)
(declare-const asset String)
(declare-const source String)
(declare-const width String)
(declare-const height String)
(declare-const field-tail String)
(define-fun header () String (str.++ "{""schema"":""Observation/v1"",""asset"":" asset))
(define-fun fields () String ",""detector"":""dimensions"",""dimension"":""image.size"",")
(define-fun generic () String
  (str.++ header fields """sources"":[" source "],""status"":""ok"",""value"":{""width"":"
          width ",""height"":" height "},""source"":" source "}"))
(define-fun fast () String
  (str.++ header fields (str.++ """sources"":[" source "],""status"":""ok"",""value"":{""width"":"
                                 width ",""height"":" height "},""source"":" source "}")))

(echo "Removing the tail object's opening brace preserves ordered fields (unsat)")
(push)
(assert (distinct (str.++ header fields field-tail)
                  (str.++ header fields (str.substr (str.++ "{" field-tail) 1 (str.len field-tail)))))
(check-sat)
(pop)

(echo "Dimension singleton composition preserves all record fragments (unsat)")
(push)
(assert (distinct generic fast))
(check-sat)
(pop)

(echo "Writing a boolean as Python text changes JSON bytes (sat)")
(push)
(assert (= width "true"))
(assert (distinct generic
  (str.++ header fields """sources"":[" source "],""status"":""ok"",""value"":{""width"":True,""height"":"
          height "},""source"":" source "}")))
(check-sat)
(pop)

(echo "Selecting index zero would suppress an invalid singleton lookup (sat)")
(push)
(declare-const requested-index Int)
(define-fun valid-index ((i Int)) Bool (or (= i 0) (= i (- 1))))
(assert (= requested-index 1))
(assert (not (valid-index requested-index)))
(assert (valid-index 0))
(check-sat)
(pop)

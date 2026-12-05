; JSONDecoder.decode consumes the longest ASCII whitespace prefix before the
; value and after raw_decode. str.lstrip with this explicit set does the same.
; Indices are Unicode character offsets, including in error positions.
(set-logic QF_AUFLIA)
(declare-const text (Array Int Int))
(declare-const start Int)
(declare-const size Int)
(declare-const regex-end Int)
(declare-const strip-end Int)
(define-fun json-space ((c Int)) Bool (or (= c 32) (= c 9) (= c 13) (= c 10)))
(assert (and (>= start 0) (<= start regex-end) (<= regex-end size)
             (<= start strip-end) (<= strip-end size)))
; The terminating position is the end or a non-whitespace character.
(assert (=> (< regex-end size) (not (json-space (select text regex-end)))))
(assert (=> (< strip-end size) (not (json-space (select text strip-end)))))
; Every position skipped by either operation is whitespace. Only the
; other operation's end can witness a disagreement, so instantiate there.
(assert (=> (< regex-end strip-end) (json-space (select text regex-end))))
(assert (=> (< strip-end regex-end) (json-space (select text strip-end))))

(echo "Regex and explicit ASCII stripping stop at the same position (unsat)")
(push)
(assert (distinct regex-end strip-end))
(check-sat)
(pop)

(echo "The remaining suffix length yields the same Extra data offset (unsat)")
(push)
(assert (= regex-end strip-end))
(assert (< regex-end size))
(assert (distinct regex-end (- size (- size strip-end))))
(check-sat)
(pop)

(echo "Unicode-space stripping can swallow non-JSON whitespace such as NBSP (sat)")
(push)
(assert (= (select text regex-end) 160))
(assert (< regex-end size))
(assert (not (json-space 160)))
(check-sat)
(pop)

; Recursion checks also depend on Python call depth before entering the
; decoder. Replacing decode with raw_decode directly can remove a frame.
(declare-const limit Int)
(declare-const parser-frames Int)
(declare-const nesting Int)
(assert (and (>= limit 1) (>= parser-frames 1) (>= nesting 0)))
(define-fun legacy-accepts () Bool (<= (+ parser-frames nesting) limit))
(define-fun inlined-accepts () Bool (<= (+ (- parser-frames 1) nesting) limit))
(echo "Removing a frame can admit a deeper otherwise identical input (sat)")
(push)
(assert (not legacy-accepts))
(assert inlined-accepts)
(check-sat)
(pop)

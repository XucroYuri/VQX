; A canonical hexdigest encodes each byte with two lowercase ASCII digits.
; Common prefixes (including "sha256:") do not decide the first difference.
(set-logic QF_LIA)
(define-fun ascii-hex ((n Int)) Int (+ n (ite (< n 10) 48 87)))
(define-fun encoded-byte ((b Int)) Int
  (+ (* 256 (ascii-hex (div b 16))) (ascii-hex (mod b 16))))
(declare-const a Int)
(declare-const b Int)
(assert (and (<= 0 a) (< a 256) (<= 0 b) (< b 256)))

(echo "Each byte pair has equal hex digits exactly when its bytes agree (unsat)")
(push)
(assert (distinct (= a b) (= (encoded-byte a) (encoded-byte b))))
(check-sat)
(pop)

(echo "The first differing byte orders its two hex digits identically (unsat)")
(push)
(assert (distinct (< a b) (< (encoded-byte a) (encoded-byte b))))
(check-sat)
(pop)

; Induction extends a prefix of a fixed-length digest by one byte. The empty
; prefixes are equal, and once a prefix differs its first difference dominates.
(declare-const prefix-raw Int)
(declare-const prefix-hex Int)
(define-fun sign ((x Int)) Int (ite (< x 0) (- 1) (ite (= x 0) 0 1)))
(define-fun extend ((prefix Int) (next Int)) Int (ite (= prefix 0) (sign next) prefix))
(echo "Extending matching prefix comparisons by a byte preserves the order (unsat)")
(push)
(assert (= prefix-hex prefix-raw))
(assert (distinct (extend prefix-raw (- a b)) (extend prefix-hex (- (encoded-byte a) (encoded-byte b)))))
(check-sat)
(pop)

(echo "Omitting the first zero digit can reverse the comparison 0f versus 10 (sat)")
(push)
(assert (= a 15))
(assert (= b 16))
(assert (< a b))
(assert (> (ascii-hex a) (ascii-hex (div b 16))))
(check-sat)
(pop)

; Each preceding physical manifest line has been accepted, and duplicates or
; malformed lines raise immediately. Count accepted unique keys, then add one.
(declare-const lines Int)
(declare-const distinct-assets Int)
(echo "Adding one accepted, previously unseen asset preserves the line number (unsat)")
(push)
(assert (= lines distinct-assets))
(assert (distinct (+ lines 2) (+ (+ distinct-assets 1) 1)))
(check-sat)
(pop)

(echo "Skipping a blank physical line would invalidate the diagnostic count (sat)")
(push)
(assert (= lines 1))
(assert (= distinct-assets 0))
(assert (distinct (+ lines 1) (+ distinct-assets 1)))
(check-sat)
(pop)

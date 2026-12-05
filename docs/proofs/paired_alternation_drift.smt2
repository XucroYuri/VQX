; Paired alternation bounds linear drift bias in competitive timing.
;
; Model: true wall times are A and B (VQX and the reference). An additive linear
; drift s >= 0 per measurement step scales the clock, so a measurement at step t
; reads base * (1 + s*t). Alternating ABAB... pairs A at 2i with B at 2i+1;
; the naive single-shot comparison measures A at 0 and B at 1 (or at n).
;
; Expected results: unsat, unsat, unsat, sat.
(set-logic QF_NRA)
(declare-fun a () Real)  ; true VQX wall
(declare-fun b () Real)  ; true reference wall
(declare-fun s () Real)  ; drift per step
(assert (and (> a 0) (> b 0) (>= s 0)))

(define-fun ab_pair ((i Real)) Real (/ (* a (+ 1 (* s (* 2 i)))) (* b (+ 1 (* s (+ (* 2 i) 1))))))
(define-fun ba_pair ((i Real)) Real (/ (* a (+ 1 (* s (+ (* 2 i) 1)))) (* b (+ 1 (* s (* 2 i))))))
(define-fun single_at_0_and_1 () Real (/ a (* b (+ 1 s))))
(define-fun single_at_0_and_n ((n Real)) Real (/ a (* b (+ 1 (* s n)))))

; Block 1: an alternating AB pair can never exceed the true ratio.  (expect unsat)
(push)
(assert (> (ab_pair 1) (/ a b)))
(check-sat)
(pop)

; Block 2: the symmetric AB/BA pair average never falls below the true ratio.  (expect unsat)
(push)
(assert (< (/ (+ (ab_pair 1) (ba_pair 1)) 2) (/ a b)))
(check-sat)
(pop)

; Block 3: no alternating pair drifts below the single-step bound.  (expect unsat)
(push)
(assert (or (< (ab_pair 0) (/ a (* b (+ 1 s))))
            (< (ab_pair 1) (/ a (* b (+ 1 s))))
            (< (ab_pair 2) (/ a (* b (+ 1 s))))))
(check-sat)
(pop)

; Block 4: the naive single-shot comparison with the reference measured n=2
; steps later reports at most half the true ratio, while every alternating
; pair stays within the single-step bound.  (expect sat)
(push)
(assert (and (= s (/ 1 2))
             (<= (single_at_0_and_n 2) (/ a (* 2 b)))
             (>= (ab_pair 0) (/ a (* b (+ 1 s))))
             (>= (ab_pair 1) (/ a (* b (+ 1 s))))))
(check-sat)
(pop)

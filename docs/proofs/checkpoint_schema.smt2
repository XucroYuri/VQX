; Project SQLite onto one checkpoint table and one transaction owner.
; SQLite makes schema changes visible in the owning transaction before commit.
; This model assumes VQX workers only create the table and never drop it.
(set-logic QF_LIA)
(set-option :produce-models true)

(declare-const committed-table Bool)
(declare-const cached-table Bool)
(declare-const visible-table Bool)
(declare-const in-transaction Bool)
(declare-const commit-succeeded Bool)
(declare-const owns-first-write Bool)
(declare-const peer-published Bool)

; A committed table persists. A new one can also be introduced by this
; transaction's commit or by a peer between separate read snapshots.
(assert (=> (not in-transaction) (= visible-table committed-table)))
(assert (=> owns-first-write (and in-transaction visible-table)))
(define-fun next-table () Bool
  (or committed-table peer-published (and in-transaction visible-table commit-succeeded)))
(define-fun updated-cache () Bool
  (or cached-table (and visible-table (not in-transaction)) (and owns-first-write commit-succeeded)))

(echo "The positive cache stays sound across local commit, rollback and peer creation (unsat)")
(push)
(assert (=> cached-table committed-table))
(assert updated-cache)
(assert (not next-table))
(check-sat)
(pop)

(echo "Caching tentative visibility can survive a schema rollback (sat)")
(push)
(assert (not committed-table))
(assert in-transaction)
(assert visible-table)
(assert (not cached-table))
(assert (not commit-succeeded))
(assert (not peer-published))
(assert (not next-table))
(define-fun old-cache-after-rollback () Bool (or cached-table visible-table))
(assert old-cache-after-rollback)
(assert (not updated-cache))
(check-sat)
(get-value (committed-table old-cache-after-rollback updated-cache))
(pop)

(echo "A cached absence can miss another connection's first commit (sat)")
(push)
(assert (not in-transaction))
(assert (not visible-table))
(assert peer-published)
(assert (distinct visible-table next-table))
(check-sat)
(get-value (visible-table peer-published next-table))
(pop)

(declare-const created Bool)
(declare-const inserted Bool)
(define-fun first-table-after () Bool (and created commit-succeeded))
(define-fun first-row-after () Bool (and inserted commit-succeeded))

(echo "From an empty database a first checkpoint commits both table and row or neither (unsat)")
(push)
; INSERT needs a table. The body reaches COMMIT only after INSERT succeeds.
(assert (=> inserted created))
(assert (=> commit-succeeded inserted))
(assert (distinct first-table-after first-row-after))
(check-sat)
(pop)

(declare-const caller-work Int)
(declare-const began Bool)
(define-fun after-failed-call () Int (ite began 0 caller-work))
(assert (> caller-work 0))
(assert (not began))

(echo "Failed nested BEGIN carries no permission to roll back the caller (unsat)")
(push)
(assert (distinct caller-work after-failed-call))
(check-sat)
(pop)

(echo "An unconditional rollback after failed nested BEGIN discards caller work (sat)")
(push)
(define-fun old-after-failed-call () Int 0)
(assert (distinct caller-work old-after-failed-call))
(check-sat)
(get-value (caller-work began old-after-failed-call after-failed-call))
(pop)

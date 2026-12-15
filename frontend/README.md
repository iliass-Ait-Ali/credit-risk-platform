# CrediFlow - customer portal

React 19 + TypeScript + Vite. A simulated consumer-lending front end for the Credit Risk
Decision Intelligence Platform. **Nothing here is a real lender**: no credit bureau, no identity
verification, no money. Every decision screen and document says so.

## Run it

```bash
make application-model     # once: trains the form-only model into artifacts/application_model/
make portal                # builds frontend/dist, serves UI + API on http://localhost:8000
```

Development with hot reload (API on :8000 in another terminal, `make api`):

```bash
make portal-install && make portal-dev     # http://localhost:5173, /v1 proxied to :8000
make portal-test                           # tsc --noEmit + vitest
```

Optional environment (see `.env.example`): `CREDIFLOW_ADMIN_KEY` opens the manual-review queue,
`PORTAL_COOKIE_SECURE=1` marks the session cookie `Secure` behind HTTPS. Point `DATABASE_URL` at a
scratch database when experimenting so test accounts stay out of `artifacts/platform.db`.

## Screens

Home -> Sign in / create account -> Personal info -> Financial info -> Loan details (live quote) ->
Review -> Processing -> **Approved** (sign agreement, printable offer) | **Declined** (reasons,
"try a lower amount" prefilled from your affordable limit) | **Under review** | Expired ->
Dashboard -> Loan details (schedule, pay next instalment, change payment day, printable
statement) -> My applications, Help. Phone widths are supported (tables become cards).

## How a decision is made

1. **Written rules** (`src/credit_risk/lending/policy.py`): instalment <= 40% of assessed income
   (additional income counts at half), minimum income, employment length by status, maximum term.
   A failure is a decline with a stated reason and a suggested affordable amount.
2. **Risk model** (`lending/form_model.py`), only for applicants who pass: LightGBM on five
   scale-free inputs, monotone-constrained, no age / gender / family status. It prices the lower
   92% (9.5% / 10.5%) and sends the riskiest 8% to manual review (12.5% if later approved).
3. The decision, its reasons and the model call are stored; each model call also lands in the
   platform audit trail (`prediction_events`, source `portal`).

## API (`/v1`, interactive docs at `/docs`)

`config`, `quote`, `auth/{register,login,logout}`, `me`, `applications` (create is idempotent on
`client_request_id`), `applications/{id}/accept`, `loans`, `loans/{id}/payments`,
`loans/{id}/payment-day`, `notifications`, and `admin/applications[/{id}/resolve]` (key-guarded).
Money is exact integer centimes on the wire; the browser only ever divides for display.

## Security notes

Passwords: salted scrypt. Sessions: random 256-bit token in an `HttpOnly`, `SameSite=Lax` cookie,
stored server-side as a SHA-256 digest. Every state-changing request needs a custom header a
cross-site form cannot send. Five failed sign-ins lock an account for 15 minutes; unknown emails
cost the same as wrong passwords. The national ID is never stored. The wizard draft lives in
`sessionStorage` (cleared when the tab closes), not `localStorage`.

## Tests

- `tests/unit/test_lending_*.py` - arithmetic (schedules sum to the cent) and rules.
- `tests/integration/test_portal_api.py` - the whole journey against a throwaway database,
  including ownership checks, lockout, CSRF header, expiry and the review queue.
- `src/lib.test.ts` - formatting and validation (vitest).
- The browser journey was driven in Edge at desktop and phone width during development; there is
  no automated browser test in CI.

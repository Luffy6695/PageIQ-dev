// Mirrors backend/api/schemas.py (the API wire format).

// The four account roles (Epic M §4). Matches backend/auth/roles.py Role values.
export type Role = 'admin' | 'operator' | 'reviewer' | 'auditor'

// The authenticated user (GET/POST /api/auth/*) — UserOut in backend/auth/routes.py.
export interface AuthUser {
  username: string
  role: Role
  must_change_password: boolean
}

// An account as the admin screen sees it — AdminUserOut in backend/auth/routes.py.
export interface AdminUser {
  user_id: string
  username: string
  role: Role
  is_active: boolean
  must_change_password: boolean
  created_at: string
  deactivated_at: string | null
}

// Create/reset response — CredentialIssuedOut: an account plus the one-time
// temporary password, shown to the admin exactly once (never stored client-side).
export interface CredentialIssued extends AdminUser {
  temporary_password: string
}

export interface Alternative {
  document_type: string
  confidence: number
}

// PageRecordOut — the tagged page record (PII fields never appear on the wire).
export interface PageRecord {
  source_file_id: string
  source_file_name: string
  source_page_number: number
  document_instance_id: string
  page_of_document: string
  document_family: string
  document_type: string
  classification_confidence: number
  review_status: string
  classified_at: string
  classifier_version: string
  alternatives: Alternative[]
  form_code: string | null
  form_revision: string | null
  document_date: string | null
  signature_present: string
  notary_present: string
  ocr_quality_score: number | null
  exception_reason: string | null
  routing_reason: string | null
  reviewer_id: string | null
  review_timestamp: string | null
}

// One configured document type (GET /api/taxonomy/types) — correction dropdown.
export interface TaxonomyType {
  name: string
  family: string
}

// One review action (POST /api/ingest/review/{upload_id}) — mirrors a corrections.csv row.
// 'reject' refuses the page (E-3): status becomes 'rejected'. 'skip' defers it
// (H-1): status becomes 'skipped', prediction untouched, and it can be reset back
// into the queue. Both are audited and send no corrected_type.
export interface ReviewAction {
  page_id: string
  action: 'confirm' | 'correct' | 'reject' | 'skip'
  reviewer_id: string
  corrected_type?: string | null
}

// ReconciliationOut — the delivery reconciliation certificate (N-COMBINED AC6).
// pages_in == pages_out + dropped + held + quarantined, remainder must be 0.
// `quarantined` (O-5) counts pages that failed processing and are held with a
// reason; optional so a stored pre-O-5 certificate still parses.
export interface Reconciliation {
  ok: boolean
  pages_in: number
  pages_out: number
  dropped: number
  held: number
  quarantined?: number
  skipped: number
  remainder: number
  missing: string[]
  extra: string[]
  duplicated: string[]
  quarantined_ids?: string[]
}

// PackageOut — result of building the delivery package (N-COMBINED-2 T1).
export interface PackageResult {
  upload_id: string
  document_count: number
  pages_packaged: number
  held_count: number
  pages_dropped: number
  package_format: string
  reconciliation: Reconciliation
}

// HandoffOut — state of the direct hand-off (N-COMBINED-2 N-6). `attempted` is
// false until a hand-off has run; `success` reports whether it reached the client.
export interface HandoffStatus {
  upload_id: string
  attempted: boolean
  success: boolean
  connector: string
  destination: string
  run_timestamp: string | null
  delivered_files: number
  message: string
  reconciliation: Reconciliation | null
}

// One row of the run's audit log for the N-5 drill-down (E-3; chain hashes omitted).
export interface AuditRecord {
  log_id: number
  timestamp: string
  action: string
  page_id: string | null
  actor_id: string
  before_value: string | null
  after_value: string | null
  confidence: number | null
  outcome: string | null
}

// A document's audit trail: the page ids queried + their events (N-5, AC3).
export interface AuditTrail {
  page_ids: string[]
  entries: AuditRecord[]
}

// UploadPipelineResponse — result of running the full pipeline on one upload.
export interface UploadPipelineResponse {
  upload_id: string
  file_name: string
  pages_processed: number
  document_instances: number
  auto_approved: number
  needs_review: number
  audit_chain_verified: boolean
  classifier_version: string
  pages: PageRecord[]
  artifacts: Record<string, string> // artifact name -> download URL
}

import {Component, OnInit} from '@angular/core';
import {HttpClient, HttpParams} from '@angular/common/http';
import {environment} from '../../../environments/environment';

/** AUDIT_VIEWER_V1: read-only view of GET /api/audit-events (admin only). */
export interface AuditEvent {
  id: number;
  created_at: string | null;
  actor_user_id: number | null;
  actor_email: string | null;
  action: string;
  target_type: string;
  target_id: string | null;
  workspace_id: number | null;
  old_value: Record<string, unknown> | null;
  new_value: Record<string, unknown> | null;
}

@Component({
  selector: 'app-audit-log',
  templateUrl: './audit-log.component.html',
})
export class AuditLogComponent implements OnInit {
  events: AuditEvent[] = [];
  displayedColumns = ['time', 'actor', 'action', 'target', 'workspace', 'change'];
  isLoading = false;
  error = '';
  limit = 50;
  offset = 0;
  targetType = '';

  constructor(private http: HttpClient) {}

  ngOnInit(): void {
    this.load();
  }

  load(): void {
    this.isLoading = true;
    this.error = '';
    let params = new HttpParams().set('limit', this.limit).set('offset', this.offset);
    if (this.targetType) params = params.set('target_type', this.targetType);
    this.http.get<AuditEvent[]>(`${environment.backendURL}/audit-events`, {params}).subscribe({
      next: rows => {
        this.events = rows ?? [];
        this.isLoading = false;
      },
      error: () => {
        this.error = 'Could not load audit events.';
        this.isLoading = false;
      },
    });
  }

  setFilter(value: string): void {
    this.targetType = value;
    this.offset = 0;
    this.load();
  }

  next(): void {
    if (this.events.length < this.limit) return;
    this.offset += this.limit;
    this.load();
  }

  prev(): void {
    if (this.offset === 0) return;
    this.offset = Math.max(0, this.offset - this.limit);
    this.load();
  }

  actor(e: AuditEvent): string {
    if (e.actor_email) return e.actor_email;
    return e.actor_user_id !== null && e.actor_user_id !== undefined ? `user ${e.actor_user_id}` : '—';
  }

  change(e: AuditEvent): string {
    const f = (v: Record<string, unknown> | null) => (v ? JSON.stringify(v) : '—');
    if (!e.old_value && !e.new_value) return '—';
    return e.old_value ? `${f(e.old_value)} → ${f(e.new_value)}` : f(e.new_value);
  }
}

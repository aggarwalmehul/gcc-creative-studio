import {ComponentFixture, TestBed} from '@angular/core/testing';
import {HttpClientTestingModule, HttpTestingController} from '@angular/common/http/testing';
import {CUSTOM_ELEMENTS_SCHEMA} from '@angular/core';
import {FormsModule} from '@angular/forms';
import {MatTableModule} from '@angular/material/table';
import {AuditLogComponent} from './audit-log.component';

describe('AuditLogComponent (AUDIT_VIEWER_V1)', () => {
  let fixture: ComponentFixture<AuditLogComponent>;
  let component: AuditLogComponent;
  let http: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      declarations: [AuditLogComponent],
      imports: [HttpClientTestingModule, FormsModule, MatTableModule],
      schemas: [CUSTOM_ELEMENTS_SCHEMA],
    }).compileComponents();
    fixture = TestBed.createComponent(AuditLogComponent);
    component = fixture.componentInstance;
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify());

  it('loads the newest audit events and names an actor without an email by id', () => {
    fixture.detectChanges();
    const req = http.expectOne(r => r.url.endsWith('/audit-events'));
    expect(req.request.params.get('limit')).toBe('50');
    expect(req.request.params.get('offset')).toBe('0');
    req.flush([{id: 2, created_at: '2026-12-03T10:49:36Z', actor_user_id: 1, actor_email: null, action: 'user.deleted',
      target_type: 'user', target_id: '12', workspace_id: null, old_value: null, new_value: null}]);
    expect(component.events.length).toBe(1);
    expect(component.actor(component.events[0])).toBe('user 1');
  });

  it('filters by target type and resets paging', () => {
    fixture.detectChanges();
    http.expectOne(r => r.url.endsWith('/audit-events')).flush([]);
    component.offset = 50;
    component.setFilter('workspace');
    const req = http.expectOne(r => r.url.endsWith('/audit-events'));
    expect(req.request.params.get('target_type')).toBe('workspace');
    expect(req.request.params.get('offset')).toBe('0');
    req.flush([]);
  });
});


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENT_DIR = BASE_DIR / "data" / "documents"

DOCUMENTS = {
    "customer_support": [
        ("support_response_sla.txt", """
CUSTOMER SUPPORT RESPONSE GUIDELINES

This is a synthetic demonstration guideline.
Customer support requests should be acknowledged professionally.
Support staff should record the issue description and customer contact details.
Urgent complaints should be prioritized for review.
Customers should receive status updates while issues remain unresolved.
"""),
        ("support_ticket_management.txt", """
SUPPORT TICKET MANAGEMENT

This is a synthetic demonstration guideline.
Every support request should be recorded in the ticket management system.
Tickets should include an issue category and priority.
Staff should document troubleshooting steps.
Resolved tickets should include a resolution summary.
"""),
        ("customer_communication.txt", """
CUSTOMER COMMUNICATION GUIDELINES

This is a synthetic demonstration guideline.
Employees should communicate clearly and respectfully.
Customer questions should receive understandable responses.
Staff should avoid making promises that are not approved.
Important customer communications should be documented.
"""),
        ("complaint_handling.txt", """
CUSTOMER COMPLAINT HANDLING

This is a synthetic demonstration guideline.
Employees should listen carefully to customer complaints.
Complaint details should be recorded accurately.
Staff should identify the department responsible for resolution.
Customers should be informed when a complaint is escalated.
"""),
        ("support_quality_assurance.txt", """
SUPPORT QUALITY ASSURANCE

This is a synthetic demonstration guideline.
Support interactions may be reviewed for service quality.
Reviews should assess accuracy, professionalism and helpfulness.
Recurring service problems should be reported to management.
Training should address identified service quality gaps.
"""),
        ("customer_feedback.txt", """
CUSTOMER FEEDBACK MANAGEMENT

This is a synthetic demonstration guideline.
Customer feedback should be collected through approved channels.
Feedback should be categorized by topic.
Recurring concerns should be shared with relevant departments.
Improvement actions should be documented.
"""),
        ("support_shift_handover.txt", """
SUPPORT SHIFT HANDOVER

This is a synthetic demonstration guideline.
Outgoing support employees should document unresolved cases.
Handover notes should identify pending actions.
Sensitive customer information must remain protected.
Incoming employees should review pending work.
"""),
        ("support_escalation_guidelines.txt", """
SUPPORT ESCALATION GUIDELINES

This is a synthetic demonstration guideline.
Complex customer issues should be escalated to the appropriate team.
Escalation records should include the issue and actions already taken.
The receiving team should acknowledge ownership.
Resolution details should be recorded in the ticket.
"""),
    ],
    "billing_refunds": [
        ("billing_invoice_management.txt", """
BILLING AND INVOICE MANAGEMENT

This is a synthetic demonstration guideline.
Invoices should contain accurate transaction information.
Billing records should be checked before an invoice is issued.
Corrections should be documented.
Customer billing information must be protected.
"""),
        ("payment_verification.txt", """
PAYMENT VERIFICATION PROCEDURE

This is a synthetic demonstration guideline.
Payment status should be verified through approved payment systems.
Employees should not rely solely on customer screenshots.
Transaction references should be recorded securely.
Unverified payments should be referred to the billing team.
"""),
        ("duplicate_payment_review.txt", """
DUPLICATE PAYMENT REVIEW

This is a synthetic demonstration guideline.
Duplicate payment reports should be investigated using transaction records.
Employees should record relevant transaction references.
Suspected duplicate charges should be referred to the responsible billing team.
Customer updates should be documented.
"""),
        ("refund_documentation.txt", """
REFUND DOCUMENTATION GUIDELINES

This is a synthetic demonstration guideline.
Refund cases should contain the transaction reference.
The reason for the request should be documented.
Approval decisions should be recorded.
Refund completion should be verified using payment records.
"""),
        ("billing_dispute_management.txt", """
BILLING DISPUTE MANAGEMENT

This is a synthetic demonstration guideline.
Billing disputes should be recorded with supporting details.
Employees should review relevant invoices and transaction records.
Unresolved disputes should be referred to the finance team.
Customers should receive clear status updates.
"""),
        ("payment_failure_support.txt", """
PAYMENT FAILURE SUPPORT

This is a synthetic demonstration guideline.
Failed payment reports should be checked against payment gateway records.
Employees should record error references.
Customers should be guided through approved troubleshooting steps.
Repeated failures should be referred to technical support.
"""),
        ("billing_audit_records.txt", """
BILLING AUDIT RECORDS

This is a synthetic demonstration guideline.
Billing adjustments should have an audit trail.
Employees should document the reason for each adjustment.
Access to billing records should be restricted.
Audit findings should be reported through approved channels.
"""),
    ],
    "data_security": [
        ("password_security.txt", """
PASSWORD SECURITY GUIDELINES

This is a synthetic demonstration guideline.
Employees must protect their account credentials.
Passwords must not be shared with colleagues.
Multi-factor authentication should be used where available.
Suspected credential exposure should be reported immediately.
"""),
        ("access_control.txt", """
SYSTEM ACCESS CONTROL

This is a synthetic demonstration guideline.
System access should follow the principle of least privilege.
Access requests should receive appropriate approval.
Access permissions should be reviewed periodically.
Access should be revoked when no longer required.
"""),
        ("data_classification.txt", """
DATA CLASSIFICATION GUIDELINES

This is a synthetic demonstration guideline.
Business information should be classified according to sensitivity.
Confidential information should use approved storage systems.
Employees should follow handling requirements for each classification.
Unusual data exposure should be reported.
"""),
        ("privacy_incident_reporting.txt", """
PRIVACY INCIDENT REPORTING

This is a synthetic demonstration guideline.
Suspected personal data exposure should be reported promptly.
Incident reports should describe the affected system.
Employees should preserve relevant evidence.
Only authorized personnel should investigate incidents.
"""),
        ("secure_file_sharing.txt", """
SECURE FILE SHARING

This is a synthetic demonstration guideline.
Business files should be shared using approved platforms.
Access permissions should be checked before sharing.
Public links should not expose confidential information.
Unnecessary access should be removed.
"""),
        ("device_security.txt", """
EMPLOYEE DEVICE SECURITY

This is a synthetic demonstration guideline.
Company devices should use approved security controls.
Devices should be locked when unattended.
Software updates should be installed through approved processes.
Lost or stolen devices should be reported immediately.
"""),
        ("data_retention.txt", """
DATA RETENTION GUIDELINES

This is a synthetic demonstration guideline.
Business records should follow approved retention schedules.
Unnecessary copies of sensitive information should be avoided.
Records should be disposed of using approved procedures.
Retention exceptions should be authorized.
"""),
    ],
    "hr_employee_operations": [
        ("employee_onboarding.txt", """
EMPLOYEE ONBOARDING

This is a synthetic demonstration guideline.
New employees should complete the onboarding process.
Required training should be documented.
System access should be approved by responsible managers.
Employees should receive relevant workplace policies.
"""),
        ("employee_attendance.txt", """
EMPLOYEE ATTENDANCE MANAGEMENT

This is a synthetic demonstration guideline.
Employees should record attendance using approved systems.
Attendance corrections should include supporting information.
Managers should review attendance exceptions.
Records should be handled confidentially.
"""),
        ("leave_request_process.txt", """
LEAVE REQUEST PROCESS

This is a synthetic demonstration guideline.
Employees should submit leave requests through the approved system.
Requests should identify the requested dates.
Managers should review requests according to company procedures.
Leave decisions should be recorded.
"""),
        ("employee_training.txt", """
EMPLOYEE TRAINING GUIDELINES

This is a synthetic demonstration guideline.
Employees should complete assigned training.
Training records should be maintained.
Managers should identify skill development needs.
Training effectiveness may be reviewed periodically.
"""),
        ("workplace_conduct.txt", """
WORKPLACE CONDUCT GUIDELINES

This is a synthetic demonstration guideline.
Employees should behave respectfully and professionally.
Workplace concerns should be reported through approved channels.
Discrimination and harassment concerns should receive appropriate attention.
Confidential reports should be handled carefully.
"""),
        ("performance_review.txt", """
EMPLOYEE PERFORMANCE REVIEW

This is a synthetic demonstration guideline.
Performance reviews should use documented work objectives.
Managers should provide constructive feedback.
Development goals should be recorded.
Review records should remain confidential.
"""),
        ("employee_exit_process.txt", """
EMPLOYEE EXIT PROCEDURE

This is a synthetic demonstration guideline.
Employee departures should follow an approved checklist.
Company equipment should be returned.
System access should be reviewed and revoked when appropriate.
Required handover information should be documented.
"""),
    ],
    "it_technical_support": [
        ("it_incident_management.txt", """
IT INCIDENT MANAGEMENT

This is a synthetic demonstration guideline.
Technical incidents should be recorded in the IT service system.
Incident reports should describe the affected service.
Technical teams should document investigation steps.
Service restoration should be confirmed.
"""),
        ("software_installation.txt", """
SOFTWARE INSTALLATION GUIDELINES

This is a synthetic demonstration guideline.
Employees should use approved software.
Installation requests should receive authorization.
Software sources should be verified.
Unapproved applications should be reported.
"""),
        ("network_troubleshooting.txt", """
NETWORK TROUBLESHOOTING

This is a synthetic demonstration guideline.
Network problems should be documented with affected locations.
Basic connectivity checks may be performed by authorized staff.
Persistent issues should be escalated to network administrators.
Resolution steps should be recorded.
"""),
        ("backup_recovery.txt", """
BACKUP AND RECOVERY GUIDELINES

This is a synthetic demonstration guideline.
Important business data should be backed up using approved systems.
Backup operations should be monitored.
Recovery procedures should be tested periodically.
Backup failures should be reported.
"""),
        ("system_maintenance.txt", """
SYSTEM MAINTENANCE PROCEDURE

This is a synthetic demonstration guideline.
System maintenance should follow an approved schedule.
Affected users should receive appropriate notifications.
Changes should be documented.
System availability should be checked after maintenance.
"""),
        ("technical_knowledge_base.txt", """
TECHNICAL KNOWLEDGE BASE MANAGEMENT

This is a synthetic demonstration guideline.
Technical solutions should be documented for future reference.
Knowledge articles should include symptoms and resolution steps.
Outdated instructions should be reviewed.
Employees should use approved technical guidance.
"""),
    ],
    "sales_crm": [
        ("sales_lead_management.txt", """
SALES LEAD MANAGEMENT

This is a synthetic demonstration guideline.
Sales leads should be recorded in the approved CRM.
Lead records should include relevant contact information.
Follow-up activities should be documented.
Duplicate records should be reviewed.
"""),
        ("crm_data_quality.txt", """
CRM DATA QUALITY

This is a synthetic demonstration guideline.
CRM records should contain accurate information.
Employees should update outdated contact details.
Duplicate customer records should be reported.
Access to customer information should remain controlled.
"""),
        ("sales_opportunity_tracking.txt", """
SALES OPPORTUNITY TRACKING

This is a synthetic demonstration guideline.
Sales opportunities should be recorded with clear descriptions.
Expected next steps should be documented.
Opportunity status should be updated regularly.
Unusual changes should be reviewed by sales managers.
"""),
        ("customer_relationship_management.txt", """
CUSTOMER RELATIONSHIP MANAGEMENT

This is a synthetic demonstration guideline.
Customer interactions should be documented in approved systems.
Employees should use accurate customer information.
Customer preferences should be handled appropriately.
Relationship concerns should be shared with responsible teams.
"""),
        ("sales_reporting.txt", """
SALES REPORTING GUIDELINES

This is a synthetic demonstration guideline.
Sales reports should use verified business records.
Report definitions should be consistent.
Sensitive customer information should be masked.
Report corrections should be documented.
"""),
    ],
    "delivery_logistics": [
        ("delivery_tracking.txt", """
DELIVERY TRACKING GUIDELINES

This is a synthetic demonstration guideline.
Shipment references should be recorded accurately.
Delivery status should be checked through approved tracking sources.
Delayed shipments should be investigated.
Customers should receive relevant status updates.
"""),
        ("shipment_damage.txt", """
DAMAGED SHIPMENT HANDLING

This is a synthetic demonstration guideline.
Reported shipment damage should be documented.
Available evidence should be collected through approved channels.
The responsible logistics team should review the case.
Resolution details should be recorded.
"""),
        ("delivery_address_verification.txt", """
DELIVERY ADDRESS VERIFICATION

This is a synthetic demonstration guideline.
Delivery addresses should be checked before dispatch.
Address corrections should be documented.
Customer contact details should be protected.
Unclear delivery information should be referred for confirmation.
"""),
        ("logistics_partner_management.txt", """
LOGISTICS PARTNER MANAGEMENT

This is a synthetic demonstration guideline.
Logistics partner details should be maintained accurately.
Service concerns should be documented.
Partner performance may be reviewed periodically.
Contract and compliance records should be protected.
"""),
        ("delivery_exception_handling.txt", """
DELIVERY EXCEPTION HANDLING

This is a synthetic demonstration guideline.
Failed delivery attempts should be recorded.
The reason for each exception should be investigated.
Follow-up actions should be assigned to the responsible team.
Customers should receive appropriate updates.
"""),
    ],
    "operations_compliance": [
        ("business_continuity.txt", """
BUSINESS CONTINUITY GUIDELINES

This is a synthetic demonstration guideline.
Critical business processes should have documented continuity plans.
Responsible employees should understand recovery procedures.
Continuity plans should be reviewed periodically.
Disruptions should be recorded and assessed.
"""),
        ("internal_audit.txt", """
INTERNAL AUDIT GUIDELINES

This is a synthetic demonstration guideline.
Audit activities should follow approved procedures.
Relevant records should be available to authorized auditors.
Findings should be documented accurately.
Corrective actions should be tracked.
"""),
        ("vendor_management.txt", """
VENDOR MANAGEMENT GUIDELINES

This is a synthetic demonstration guideline.
Vendor information should be maintained in approved records.
Vendor reviews should consider service and compliance requirements.
Contract changes should receive authorization.
Vendor access to company data should be controlled.
"""),
        ("records_management.txt", """
BUSINESS RECORDS MANAGEMENT

This is a synthetic demonstration guideline.
Business records should be accurate and traceable.
Records should be stored in approved locations.
Changes should preserve an appropriate audit history.
Access should be limited to authorized employees.
"""),
    ],
}


def create_documents():
    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)

    created = 0
    skipped = 0

    for category, documents in DOCUMENTS.items():
        for filename, content in documents:
            file_path = DOCUMENT_DIR / filename

            # Never overwrite an existing document.
            if file_path.exists():
                skipped += 1
                continue

            file_path.write_text(content.strip() + "\n", encoding="utf-8")
            created += 1

    print("Enterprise Sample Document Generator")
    print("-------------------------------------")
    print("New documents created:", created)
    print("Existing files skipped:", skipped)
    print("Total TXT documents:", len(list(DOCUMENT_DIR.glob("*.txt"))))
    print("Document folder:", DOCUMENT_DIR)


if __name__ == "__main__":
    create_documents()

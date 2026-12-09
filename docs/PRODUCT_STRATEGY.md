# Doppelgänger — Product Strategy

**Product direction:** QA-first, business-oriented Quality Engineering Intelligence Platform  
**Product ambition:** Platform  
**Initial market:** Software quality assurance  
**Target customers:** SMB and enterprise software organizations  
**Status:** Product strategy and proposed roadmap; capabilities below are not claims of current implementation.

## 1. Product thesis

Doppelgänger aims to become a Quality Engineering Intelligence Platform that helps software organizations understand software changes, validate requirements, improve test coverage, investigate defects, and make better-informed release decisions.

Engineering knowledge is fragmented across requirements, issue trackers, source repositories, test management systems, CI/CD pipelines, release records, and production incidents. This fragmentation makes it difficult to determine what changed, what should be tested, why a failure occurred, and whether the available evidence supports a release decision.

Doppelgänger will connect these sources into a project-specific quality context and use evidence-backed AI workflows to help teams act on that context.

**Product promise:** Understand the software. Understand its risks. Validate its quality. Learn from every failure.

The product is not intended to be another generic chatbot or a standalone test-case generator. Its value should come from connected engineering context, traceability, change-impact intelligence, and verifiable workflows.

## 2. Initial customer and market

### Users
- QA engineers and software testers
- SDETs and test automation engineers
- QA leads and managers
- Engineering managers and release owners

### Economic buyers
- Heads of Engineering
- QA Directors and VPs
- CTOs
- Technology and product leadership

### Customer segments
- **SMB software teams:** Need leverage for limited QA capacity and repeatable testing workflows.
- **Growing SaaS companies:** Need regression intelligence as products, teams, and release frequency grow.
- **Enterprise engineering organizations:** Need connected quality context, governance, traceability, and integration with existing systems.

The product should support both SMB and enterprise customers, but the first release should optimize for one coherent workflow rather than attempt to satisfy every segment at once.

## 3. Differentiation

The proposed differentiation is a connected quality intelligence system, not simply the use of a language model.

### Quality Context Graph
Connect requirements, acceptance criteria, test cases, executions, defects, code changes, and releases. Begin with a relational data model and explicit traceability links; introduce graph infrastructure only if demonstrated scale or query requirements justify it.

### EvidenceTrace
Attach important conclusions and recommendations to source requirements, tickets, test results, code changes, or documents. Distinguish verified facts, inferred relationships, missing evidence, and uncertainty. Never present an unsupported model-generated claim as verified.

### Change Impact Intelligence
Use available change information and established traceability to identify potentially affected requirements, components, and regression tests. Explain why each item is suggested and show the evidence. Recommendations are not proof that a test is sufficient or that an unlisted area is unaffected.

### Adversarial QA
Use separate analysis and review stages to challenge test plans, identify missing conditions, and assess generated scenarios. Measure whether this improves quality before adding expensive multi-agent complexity.

### Failure Intelligence
Connect defects and test failures to related requirements, changes, prior incidents, and previous investigations to reduce repeated manual discovery.

### Release Assurance
Summarize unresolved defects, test evidence, coverage gaps, and known risks to support human release decisions. The product must not silently make or imply release approvals.

## 4. Initial MVP: Requirements-to-Regression Intelligence

The first complete workflow is:

1. A user creates a QA project and provides a requirement, user story, bug report, or change summary.
2. Doppelgänger extracts functional requirements, acceptance criteria, assumptions, and ambiguities.
3. It generates structured positive, negative, boundary, and exception test scenarios.
4. Each generated test case links back to the source requirement or acceptance criterion.
5. Users review, edit, approve, organize, and export test cases.
6. Where project context exists, Doppelgänger identifies related existing tests and potential duplicates.
7. It suggests potentially affected regression areas from supplied change information and traceability.
8. It produces a reviewable QA analysis with evidence, limitations, and unresolved questions.

### MVP capabilities
- QA project management and project context
- Requirement and document ingestion
- Requirement and acceptance-criteria analysis
- Ambiguity and missing-condition identification
- Structured test-case generation
- Requirement-to-test traceability
- Test-case review, editing, approval, and organization
- Basic defect intake and linking
- Evidence references and activity history
- Explainable regression suggestions based on available change context

### Explicitly out of scope for the first MVP
- Autonomous browser testing
- Replacing Jira, Azure DevOps, or established test management platforms
- Autonomous production deployments or release approvals
- Broad predictive analytics
- A large integration marketplace
- Complex multi-agent orchestration without measured benefit

## 5. Business model

Use a B2B SaaS model, with enterprise deployment and support options as the product matures.

Potential plans:
- **Starter:** Small QA teams, limited projects and usage.
- **Team:** Growing teams, collaboration, shared project context, and higher usage.
- **Business:** Multiple projects and teams, integrations, administration, and governance.
- **Enterprise:** Custom annual agreements, advanced access controls, deployment options, support, and negotiated usage.

Potential pricing dimensions include seats, connected projects, analyzed changes, workflow volume, and enterprise deployment requirements. Final pricing must follow customer discovery, willingness-to-pay research, and measured infrastructure costs. Do not present speculative prices as established.

The commercial value proposition should focus on reduced manual QA effort, faster investigation, improved traceability, more effective regression selection, and better-supported release decisions—not generic access to AI.

## 6. Technical transformation

Preserve and evolve the existing application rather than rewrite it.

### Existing foundation
- React, TypeScript, and Vite frontend
- FastAPI backend
- LiteLLM-based provider integration and model routing
- Existing authentication and session handling
- SQLite persistence
- PDF, DOCX, text, CSV, and image processing capabilities
- Existing backend and frontend test suites

### Target domain model
Introduce domain concepts incrementally:
- Organization
- User
- Membership
- Workspace
- Project
- Requirement
- AcceptanceCriterion
- TestSuite
- TestCase
- TestExecution
- Defect
- Evidence
- TraceabilityLink
- ChangeRecord
- AuditEvent

All organization-owned data must be tenant-scoped and authorized at the API and data-access layers. Tenant isolation must be tested, not assumed.

### Architecture principles
- Start with a modular monolith and clearly separated domain services.
- Keep AI orchestration behind domain-specific application services.
- Store structured business records separately from conversational history.
- Persist source references and provenance for generated analysis.
- Treat model output as untrusted until validated against schemas and evidence.
- Require human review for consequential actions and release decisions.
- Use explicit database migrations.
- Move from SQLite to PostgreSQL before production multi-tenant or concurrent business use; plan and test the migration rather than copying a live SQLite database.
- Add integrations through explicit connector boundaries and scoped credentials.
- Introduce vector search, graph databases, queues, or microservices only when measurable requirements justify them.
- Keep provider selection and infrastructure details out of the customer-facing workflow unless operationally necessary.

## 7. Delivery roadmap

### Milestone 0 — Product and architecture foundation
- Establish QA-first product language and positioning.
- Document existing implementation and capability boundaries.
- Define domain boundaries, MVP acceptance criteria, and architecture decisions.
- Preserve a reliable baseline of backend and frontend tests.

### Milestone 1 — Organization and project foundation
- Organization/workspace/project model
- Membership and role-based authorization
- Tenant-scoped data access and isolation tests
- QA-oriented navigation and project experience

### Milestone 2 — Requirements intelligence
- Requirement and document ingestion
- Structured extraction and validation
- Acceptance criteria and ambiguity analysis
- Source provenance and evidence references

### Milestone 3 — Test intelligence
- Test scenario and case generation
- Schema validation and quality checks
- Requirement-to-test traceability
- Review, edit, approve, and export workflows

### Milestone 4 — Defect and regression intelligence
- Defect intake and relationships
- Change records and impact analysis
- Explainable regression suggestions
- Historical failure context

### Milestone 5 — Integrations and commercial readiness
- GitHub and issue-tracker integrations
- CI/test execution integrations
- Audit and administration controls
- Billing, deployment, support, and pilot evaluation

## 8. Success measures

Measure product value with real pilot data:
- Time required to turn a requirement into reviewed test cases
- Percentage of generated test cases accepted after review
- Defects or requirement conditions found during QA review
- Duplicate or redundant test effort reduced
- Time to investigate recurring failures
- Regression recommendations accepted and validated by QA
- Active team usage and workflow completion
- Customer retention and willingness to pay

Do not claim quality improvements until they are measured against a documented baseline.

## 9. Product and engineering guardrails

1. Build for a specific business workflow before expanding the platform.
2. Every major feature must have a named user, a real problem, and measurable acceptance criteria.
3. Preserve traceability between source evidence and AI-generated outputs.
4. Clearly label uncertainty, assumptions, and missing information.
5. Never fabricate test execution, integrations, source evidence, or completed actions.
6. Keep human approval for consequential QA and release decisions.
7. Protect customer data through tenant isolation, least-privilege access, and secure credential handling.
8. Do not use confidential employer or customer data without explicit authorization.
9. Maintain automated tests and commit each validated milestone immediately.
10. Distinguish implemented capabilities from planned capabilities in product copy and documentation.

## 10. Product vision

Doppelgänger will evolve from a QA-focused workflow product into a broader Quality Engineering Intelligence Platform: a system that continuously connects engineering knowledge, understands change, supports validation, learns from failures, and helps organizations make evidence-backed software delivery decisions.

**One platform. Connected quality context. Evidence-backed engineering decisions.**

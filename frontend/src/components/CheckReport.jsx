import './CheckReport.css'

function formatPercent(value) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return 'N/A'
  return `${(Number(value) * 100).toFixed(1)}%`
}

const overallLabels = {
  likely_fake: 'Likely Fake',
  likely_real: 'Likely Real',
  uncertain: 'Uncertain'
}

const verdictLabels = {
  SUPPORTED: 'Supported',
  REFUTED: 'Refuted',
  NOT_ENOUGH_INFO: 'Not Enough Info'
}

function CheckReport({ report }) {
  if (!report) return null

  const overallClass = report.overall_verdict?.replaceAll('_', '-') || 'uncertain'
  const classifierUsesScore = report.classifier?.score_type !== 'probability'
  const fakeLabel = classifierUsesScore ? 'Fake Score' : 'Fake'
  const realLabel = classifierUsesScore ? 'Real Score' : 'Real'

  return (
    <section className="check-report">
      <div className="report-header">
        <div>
          <h3>{overallLabels[report.overall_verdict] || 'Uncertain'}</h3>
          <p>Overall confidence: {formatPercent(report.overall_confidence)}</p>
        </div>
        <span className={`overall-badge ${overallClass}`}>
          {overallLabels[report.overall_verdict] || 'Uncertain'}
        </span>
      </div>

      <div className="report-section classifier-section">
        <h4>Classifier</h4>
        <div className="report-grid">
          <p><strong>Label:</strong> {report.classifier?.label || 'N/A'}</p>
          <p><strong>Confidence:</strong> {formatPercent(report.classifier?.confidence)}</p>
          <p><strong>{fakeLabel}:</strong> {formatPercent(report.classifier?.probability_fake)}</p>
          <p><strong>{realLabel}:</strong> {formatPercent(report.classifier?.probability_real)}</p>
          <p className="wide"><strong>Model:</strong> {report.classifier?.model || 'N/A'}</p>
        </div>
        {report.classifier?.warning && <p className="classifier-warning">{report.classifier.warning}</p>}
      </div>

      <div className="report-section summary-section">
        <h4>Claims</h4>
        <div className="summary-grid">
          <span><strong>{report.summary?.total_claims ?? 0}</strong>Total</span>
          <span><strong>{report.summary?.supported ?? 0}</strong>Supported</span>
          <span><strong>{report.summary?.refuted ?? 0}</strong>Refuted</span>
          <span><strong>{report.summary?.nei ?? 0}</strong>NEI</span>
        </div>
      </div>

      {report.warnings?.length > 0 && (
        <div className="report-warning">
          {report.warnings.map((warning, index) => (
            <p key={index}>{warning}</p>
          ))}
        </div>
      )}

      <div className="claims-list">
        {report.claims?.length > 0 ? (
          report.claims.map((claim, index) => (
            <article key={`${claim.claim_text}-${index}`} className={`claim-item ${claim.verdict?.toLowerCase()}`}>
              <div className="claim-title-row">
                <h5>{claim.claim_text}</h5>
                <span>{verdictLabels[claim.verdict] || claim.verdict}</span>
              </div>
              <p className="claim-confidence">Confidence: {formatPercent(claim.confidence)}</p>
              {claim.reasoning && <p className="claim-reasoning">{claim.reasoning}</p>}
              {claim.evidence?.length > 0 && (
                <div className="evidence-list">
                  {claim.evidence.map((item, evidenceIndex) => (
                    <a
                      key={`${item.url}-${evidenceIndex}`}
                      href={item.url}
                      target="_blank"
                      rel="noreferrer"
                      className="evidence-item"
                    >
                      <strong>{item.title}</strong>
                      <span>{item.snippet}</span>
                    </a>
                  ))}
                </div>
              )}
            </article>
          ))
        ) : (
          <p className="empty-claims">No claim-level checks were returned.</p>
        )}
      </div>
    </section>
  )
}

export default CheckReport

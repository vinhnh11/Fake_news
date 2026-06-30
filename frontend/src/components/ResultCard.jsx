function formatPercent(value) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return 'N/A'
  return `${Number(value).toFixed(2)}%`
}

function ResultCard({ result }) {
  const isReal = result.label === 'real'
  const usesScore = result.score_type !== 'probability' || result.model?.includes('LinearSVC')
  const fakeLabel = usesScore ? 'Fake Score' : 'Fake Probability'
  const realLabel = usesScore ? 'Real Score' : 'Real Probability'

  return (
    <div className={`result ${isReal ? 'real' : 'fake'}`}>
      <h3>{isReal ? 'Likely Real' : 'Likely Fake'}</h3>
      <div className="result-grid">
        <p><strong>Prediction:</strong> {result.prediction}</p>
        <p><strong>Confidence:</strong> {formatPercent(result.confidence_percent ?? result.confidence * 100)}</p>
        {result.probability_fake !== undefined && result.probability_fake !== null && (
          <p><strong>{fakeLabel}:</strong> {formatPercent(result.probability_fake * 100)}</p>
        )}
        {result.probability_real !== undefined && result.probability_real !== null && (
          <p><strong>{realLabel}:</strong> {formatPercent(result.probability_real * 100)}</p>
        )}
        <p><strong>Model:</strong> {result.model}</p>
        {result.title && <p><strong>Title:</strong> {result.title}</p>}
        {result.word_count && <p><strong>Word Count:</strong> {result.word_count}</p>}
      </div>
      {result.text_preview && (
        <div className="preview">
          <strong>Text Preview</strong>
          <p>{result.text_preview}</p>
        </div>
      )}
      {result.warning && <div className="warning">{result.warning}</div>}
    </div>
  )
}

export default ResultCard

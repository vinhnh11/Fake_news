function formatMetric(value) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return 'N/A'
  return `${(Number(value) * 100).toFixed(2)}%`
}

function ModelInfoCard({ info }) {
  if (!info) {
    return (
      <section className="model-info">
        <h2>Model Status</h2>
        <p>Loading model information...</p>
      </section>
    )
  }

  if (info.status !== 'ready') {
    return (
      <section className="model-info">
        <h2>Model Status</h2>
        <p>{info.message || 'Model is not ready.'}</p>
      </section>
    )
  }

  const metrics = info.metrics || {}
  const datasetSize = info.dataset_size ?? metrics.dataset_size
  const trainSize = info.train_size ?? metrics.train_size
  const testSize = info.test_size ?? metrics.test_size
  const f1Score = metrics.f1_score ?? metrics.f1

  return (
    <section className="model-info">
      <h2>Model Info</h2>
      <div className="model-grid">
        <span>Model Name</span>
        <strong>{metrics.model_name ?? info.model}</strong>
        <span>Dataset Size</span>
        <strong>{datasetSize ?? 'N/A'}</strong>
        <span>Train Size</span>
        <strong>{trainSize ?? 'N/A'}</strong>
        <span>Test Size</span>
        <strong>{testSize ?? 'N/A'}</strong>
        <span>Accuracy</span>
        <strong>{formatMetric(metrics.accuracy)}</strong>
        <span>Precision</span>
        <strong>{formatMetric(metrics.precision)}</strong>
        <span>Recall</span>
        <strong>{formatMetric(metrics.recall)}</strong>
        <span>F1 Score</span>
        <strong>{formatMetric(f1Score)}</strong>
      </div>
    </section>
  )
}

export default ModelInfoCard

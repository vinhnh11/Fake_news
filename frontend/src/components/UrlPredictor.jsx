import { useState } from 'react'
import axios from 'axios'
import { Clipboard, RotateCcw, SearchCheck } from 'lucide-react'
import ResultCard from './ResultCard'
import './Predictor.css'

const EXAMPLE_URL = 'https://en.wikipedia.org/wiki/Fake_news'

function friendlyError(err) {
  if (!err.response) return 'Backend unavailable. Make sure the FastAPI server is running.'

  const detail = err.response?.data?.detail || ''
  const lower = detail.toLowerCase()

  if (lower.includes('connection') || lower.includes('crawl4ai service')) {
    return 'Crawl4AI is unavailable. Start the Crawl4AI Docker service and try again.'
  }
  if (lower.includes('insufficient content') || lower.includes('too short')) {
    return 'Extracted content is too short. Try another URL or paste the article text manually.'
  }
  if (lower.includes('blocked') || lower.includes('failed on navigating') || lower.includes('refused')) {
    return 'This website blocked crawling or could not be loaded. Try another public article URL.'
  }

  return detail || 'Could not extract this article. Try another URL or paste the text manually.'
}

function UrlPredictor() {
  const [url, setUrl] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const handlePredict = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const response = await axios.post('/api/predict', { url })
      setResult(response.data)
    } catch (err) {
      setError(friendlyError(err))
    } finally {
      setLoading(false)
    }
  }

  const fillExample = () => {
    setUrl(EXAMPLE_URL)
    setError(null)
    setResult(null)
  }

  const clearForm = () => {
    setUrl('')
    setError(null)
    setResult(null)
  }

  return (
    <div className="predictor">
      <form onSubmit={handlePredict}>
        <div className="form-group">
          <label htmlFor="url">Article URL</label>
          <input
            id="url"
            type="url"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder="https://example.com/article"
            required
          />
        </div>
        <div className="actions">
          <button type="submit" disabled={loading}>
            <SearchCheck size={18} aria-hidden="true" />
            {loading ? 'Extracting article from URL...' : 'Check Article'}
          </button>
          <button type="button" className="secondary" onClick={fillExample} disabled={loading}>
            <Clipboard size={18} aria-hidden="true" />
            Example URL
          </button>
          <button type="button" className="secondary" onClick={clearForm} disabled={loading}>
            <RotateCcw size={18} aria-hidden="true" />
            Clear
          </button>
        </div>
      </form>

      {error && <div className="error">{error}</div>}
      {result && <ResultCard result={result} />}
    </div>
  )
}

export default UrlPredictor

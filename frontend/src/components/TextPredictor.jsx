import { useState } from 'react'
import axios from 'axios'
import { Clipboard, RotateCcw, SearchCheck } from 'lucide-react'
import ResultCard from './ResultCard'
import './Predictor.css'

const EXAMPLE_TITLE = 'Local school announces new science program'
const EXAMPLE_TEXT = 'The city school district announced a new after-school science program for middle school students. The program will include robotics workshops, biology labs, and guest talks from local university researchers. District officials said the goal is to help students build practical skills and explore science careers.'

function friendlyError(err) {
  if (!err.response) return 'Backend unavailable. Make sure the FastAPI server is running.'
  return err.response?.data?.detail || 'Could not analyze this article. Please try again.'
}

function TextPredictor() {
  const [title, setTitle] = useState('')
  const [text, setText] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const handlePredict = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const response = await axios.post('/api/predict', { title, text })
      setResult({
        ...response.data,
        title,
        word_count: text.trim().split(/\s+/).filter(Boolean).length,
        text_preview: text.length > 220 ? `${text.slice(0, 220)}...` : text
      })
    } catch (err) {
      setError(friendlyError(err))
    } finally {
      setLoading(false)
    }
  }

  const fillExample = () => {
    setTitle(EXAMPLE_TITLE)
    setText(EXAMPLE_TEXT)
    setError(null)
    setResult(null)
  }

  const clearForm = () => {
    setTitle('')
    setText('')
    setError(null)
    setResult(null)
  }

  return (
    <div className="predictor">
      <form onSubmit={handlePredict}>
        <div className="form-group">
          <label htmlFor="title">Article Title</label>
          <input
            id="title"
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Enter article title"
            required
          />
        </div>

        <div className="form-group">
          <label htmlFor="text">Article Text</label>
          <textarea
            id="text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste article content here"
            required
          />
        </div>

        <div className="actions">
          <button type="submit" disabled={loading}>
            <SearchCheck size={18} aria-hidden="true" />
            {loading ? 'Analyzing article...' : 'Check Article'}
          </button>
          <button type="button" className="secondary" onClick={fillExample} disabled={loading}>
            <Clipboard size={18} aria-hidden="true" />
            Example Text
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

export default TextPredictor

import { useEffect, useState } from 'react'
import axios from 'axios'
import {
  Activity,
  Clipboard,
  FileText,
  Link2,
  RotateCcw,
  SearchCheck,
  ShieldCheck
} from 'lucide-react'
import './App.css'
import UrlPredictor from './components/UrlPredictor'
import TextPredictor from './components/TextPredictor'
import ModelInfoCard from './components/ModelInfoCard'
import CheckReport from './components/CheckReport'

const FACT_EXAMPLE_TITLE = 'NASA successfully lands new rover on Mars'
const FACT_EXAMPLE_TEXT = 'NASA announced that a new rover successfully landed on Mars after a seven-month journey. Mission engineers said the rover will collect rock samples, study the planet geology, and test new systems for future exploration.'
const FACT_EXAMPLE_URL = 'https://en.wikipedia.org/wiki/Climate_change'

const tabs = [
  { id: 'url', label: 'URL', icon: Link2 },
  { id: 'text', label: 'Text', icon: FileText },
  { id: 'fact', label: 'Fact Check', icon: ShieldCheck }
]

function factCheckError(err) {
  if (!err.response) return 'Backend unavailable. Make sure the FastAPI server is running.'
  return err.response?.data?.detail || 'Could not run the fact check. Please try again.'
}

function FactCheckPanel() {
  const [mode, setMode] = useState('text')
  const [url, setUrl] = useState('')
  const [title, setTitle] = useState('')
  const [text, setText] = useState('')
  const [loading, setLoading] = useState(false)
  const [report, setReport] = useState(null)
  const [error, setError] = useState(null)

  const handleCheck = async (e) => {
    e.preventDefault()
    setLoading(true)
    setReport(null)
    setError(null)

    try {
      const payload = mode === 'url' ? { url } : { title, text }
      const response = await axios.post('/api/check', payload)
      setReport(response.data)
    } catch (err) {
      setError(factCheckError(err))
    } finally {
      setLoading(false)
    }
  }

  const fillExample = () => {
    if (mode === 'url') {
      setUrl(FACT_EXAMPLE_URL)
    } else {
      setTitle(FACT_EXAMPLE_TITLE)
      setText(FACT_EXAMPLE_TEXT)
    }
    setReport(null)
    setError(null)
  }

  const clearForm = () => {
    setUrl('')
    setTitle('')
    setText('')
    setReport(null)
    setError(null)
  }

  const switchMode = (nextMode) => {
    setMode(nextMode)
    setReport(null)
    setError(null)
  }

  return (
    <div className="fact-check-panel">
      <div className="mode-toggle" role="tablist" aria-label="Fact check mode">
        <button
          type="button"
          className={mode === 'text' ? 'active' : ''}
          onClick={() => switchMode('text')}
        >
          <FileText size={16} aria-hidden="true" />
          Text
        </button>
        <button
          type="button"
          className={mode === 'url' ? 'active' : ''}
          onClick={() => switchMode('url')}
        >
          <Link2 size={16} aria-hidden="true" />
          URL
        </button>
      </div>

      <form onSubmit={handleCheck} className="fact-check-form">
        {mode === 'url' ? (
          <div className="form-group">
            <label htmlFor="fact-url">Article URL</label>
            <input
              id="fact-url"
              type="url"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://example.com/article"
              required
            />
          </div>
        ) : (
          <>
            <div className="form-group">
              <label htmlFor="fact-title">Article Title</label>
              <input
                id="fact-title"
                type="text"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Enter article title"
                required
              />
            </div>
            <div className="form-group">
              <label htmlFor="fact-text">Article Text</label>
              <textarea
                id="fact-text"
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Paste article content here"
                required
              />
            </div>
          </>
        )}

        <div className="actions">
          <button type="submit" disabled={loading}>
            <SearchCheck size={18} aria-hidden="true" />
            {loading ? 'Checking article...' : 'Run Fact Check'}
          </button>
          <button type="button" className="secondary" onClick={fillExample} disabled={loading}>
            <Clipboard size={18} aria-hidden="true" />
            Example
          </button>
          <button type="button" className="secondary" onClick={clearForm} disabled={loading}>
            <RotateCcw size={18} aria-hidden="true" />
            Clear
          </button>
        </div>
      </form>

      {error && <div className="error">{error}</div>}
      {report && <CheckReport report={report} />}
    </div>
  )
}

function App() {
  const [activeTab, setActiveTab] = useState('url')
  const [modelInfo, setModelInfo] = useState(null)

  useEffect(() => {
    axios.get('/api/model-info')
      .then((response) => setModelInfo(response.data))
      .catch(() => setModelInfo({
        status: 'unavailable',
        message: 'Backend unavailable. Start FastAPI to load model details.'
      }))
  }, [])

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand-mark" aria-hidden="true">
          <Activity size={24} />
        </div>
        <div>
          <h1>Fake News Detection System</h1>
          <p>End-to-end article classification with optional claim-level verification.</p>
        </div>
      </header>

      <main className="app-main">
        <div className="overview-grid">
          <ModelInfoCard info={modelInfo} />

          <div className="notice-stack">
            <div className="disclaimer">
              This demo estimates whether an article is likely fake or real from patterns in the training dataset.
            </div>

            <div className="language-note">
              Best results come from English news articles similar to the training data.
            </div>
          </div>
        </div>

        <div className="workspace">
          <div className="tabs" role="tablist" aria-label="Analysis mode">
            {tabs.map((tab) => {
              const Icon = tab.icon
              return (
                <button
                  key={tab.id}
                  type="button"
                  className={`tab-btn ${activeTab === tab.id ? 'active' : ''}`}
                  onClick={() => setActiveTab(tab.id)}
                >
                  <Icon size={17} aria-hidden="true" />
                  {tab.label}
                </button>
              )
            })}
          </div>

          <div className="tab-content">
            {activeTab === 'url' && <UrlPredictor />}
            {activeTab === 'text' && <TextPredictor />}
            {activeTab === 'fact' && <FactCheckPanel />}
          </div>
        </div>
      </main>

      <footer className="app-footer">
        <p>Crawl4AI is required for URL checks.</p>
      </footer>
    </div>
  )
}

export default App

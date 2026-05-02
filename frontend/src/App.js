import React, { useState } from "react";
import axios from "axios";
import { 
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, 
  RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, Legend,
  CartesianGrid
} from 'recharts';
import { 
  Sparkles, Languages, ArrowRight, Activity, 
  CheckCircle, AlertTriangle, XCircle, ThumbsUp, ThumbsDown,
  Info, Cpu, RefreshCw, Zap, Search
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import './App.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || "http://localhost:8000";

function App() {
  const [text, setText] = useState("");
  const [lang, setLang] = useState("hi");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [correctedTranslation, setCorrectedTranslation] = useState("");
  const [feedbackMessage, setFeedbackMessage] = useState("");

  const translate = async () => {
    if (!text.trim() || loading) return;
    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE_URL}/translate`, {
        text,
        language: lang
      });
      setResult(res.data);
      setCorrectedTranslation("");
      setFeedbackMessage("");
    } catch (error) {
      console.error("ERROR:", error);
      alert("Backend not connected or Error during translation");
    } finally {
      setLoading(false);
    }
  }

  const sendFeedback = async (rating) => {
    if (!result) return;
    try {
      await axios.post(`${API_BASE_URL}/feedback`, {
        source: text,
        language: lang,
        original_translation: result.original_translation,
        optimized_translation: result.translation,
        corrected_translation: correctedTranslation,
        rating,
        quality_score: result.quality_score
      });
      setFeedbackMessage("Feedback saved successfully!");
      setTimeout(() => setFeedbackMessage(""), 3000);
    } catch (error) {
      console.error("FEEDBACK ERROR:", error);
      setFeedbackMessage("Could not save feedback");
    }
  }

  const getStatusColor = (status) => {
    if (status === "Good") return "good";
    if (status === "Medium") return "medium";
    return "poor";
  };

  const getStatusIcon = (status) => {
    if (status === "Good") return <CheckCircle size={24} />;
    if (status === "Medium") return <AlertTriangle size={24} />;
    return <XCircle size={24} />;
  };

  // Prepare chart data
  const comparisonData = result ? [
    {
      name: 'Quality',
      Original: result.original_quality_score,
      Optimized: result.quality_score,
    },
    {
      name: 'Semantic',
      Original: result.original_semantic_preservation_score,
      Optimized: result.semantic_preservation_score,
    },
    {
      name: 'LSTM Model',
      Original: result.original_model_score,
      Optimized: result.model_score,
    }
  ] : [];

  const radarData = result ? [
    { subject: 'Quality Score', A: result.original_quality_score * 100, B: result.quality_score * 100, fullMark: 100 },
    { subject: 'Semantic', A: result.original_semantic_preservation_score * 100, B: result.semantic_preservation_score * 100, fullMark: 100 },
    { subject: 'Direct Semantic', A: result.original_direct_semantic_score * 100, B: result.direct_semantic_score * 100, fullMark: 100 },
    { subject: 'Back Translation', A: result.original_back_translation_score * 100, B: result.back_translation_score * 100, fullMark: 100 },
    { subject: 'LSTM Model', A: result.original_model_score * 100, B: result.model_score * 100, fullMark: 100 },
  ] : [];

  return (
    <div className="app-container">
      <div className="bg-glow-1"></div>
      <div className="bg-glow-2"></div>

      <header className="header">
        <motion.div 
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
        >
          <h1>DeepQE<span className="gradient-text">-Opt</span></h1>
          <p>Advanced Quality Estimation & Translation Optimization Platform</p>
        </motion.div>
      </header>

      <main className="main-content">
        <motion.div 
          className="glass-panel input-section"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.1 }}
        >
          <div className="input-header">
            <h2><Languages className="card-icon" /> Source Text</h2>
            <select className="lang-select" value={lang} onChange={(e)=>setLang(e.target.value)}>
              <option value="hi">English to Hindi</option>
              <option value="mr">English to Marathi</option>
            </select>
          </div>
          
          <textarea 
            className="text-input"
            value={text} 
            onChange={(e)=>setText(e.target.value)}
            placeholder="Enter text to translate and optimize..."
          />
          
          <button 
            className="translate-btn"
            disabled={loading || !text.trim()} 
            onClick={translate}
          >
            {loading ? (
              <><RefreshCw className="spinner" /> Analyzing & Optimizing...</>
            ) : (
              <><Sparkles /> Translate & Optimize</>
            )}
          </button>
        </motion.div>

        <AnimatePresence>
          {result && (
            <motion.div 
              className="results-grid"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95 }}
              transition={{ duration: 0.5 }}
            >
              
              {/* Translations Box */}
              <div className="glass-panel card">
                <div className="card-header">
                  <Activity className="card-icon" />
                  <h3>Translation Results</h3>
                </div>
                
                <div className="translation-box">
                  <div className="translation-label">Original Translation</div>
                  <div className="translation-text">{result.original_translation || result.translation}</div>
                </div>

                <div className="translation-box" style={{ borderColor: result.optimized ? 'var(--accent-primary)' : 'var(--border-color)' }}>
                  {result.optimized && <div className="optimized-badge">Optimized</div>}
                  <div className="translation-label">Final Translation</div>
                  <div className="translation-text" style={{ color: result.optimized ? 'var(--text-primary)' : 'var(--text-secondary)'}}>
                    {result.translation}
                  </div>
                </div>

                <div className="stats-grid">
                  <div className="stat-item">
                    <span className="stat-label">Final Quality</span>
                    <span className={`stat-value ${getStatusColor(result.status)}`}>
                      {(result.quality_score * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Semantic Score</span>
                    <span className="stat-value" style={{ color: 'var(--accent-primary)'}}>
                      {(result.semantic_preservation_score * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>

                <div className={`status-banner ${getStatusColor(result.status)}`}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    {getStatusIcon(result.status)}
                    <span>Translation Quality: {result.status}</span>
                  </div>
                  <span style={{ fontSize: '0.8rem', opacity: 0.8 }}>Time: {result.response_time}s</span>
                </div>
              </div>

              {/* Analytics Box */}
              <div className="glass-panel card">
                <div className="card-header">
                  <Activity className="card-icon" />
                  <h3>Metrics & Analysis</h3>
                </div>

                <div className="chart-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={comparisonData} margin={{ top: 20, right: 30, left: -20, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                      <XAxis dataKey="name" stroke="var(--text-secondary)" tick={{fill: 'var(--text-secondary)', fontSize: 12}} />
                      <YAxis stroke="var(--text-secondary)" tick={{fill: 'var(--text-secondary)', fontSize: 12}} domain={[0, 1]} />
                      <Tooltip 
                        contentStyle={{ backgroundColor: 'var(--bg-surface-elevated)', border: 'none', borderRadius: '8px', color: 'var(--text-primary)' }}
                        itemStyle={{ color: 'var(--text-primary)' }}
                      />
                      <Legend />
                      <Bar dataKey="Original" fill="var(--text-tertiary)" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Optimized" fill="var(--accent-primary)" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className="details-list mt-4">
                  {result.optimization_applied && (
                    <>
                      <div className="detail-row">
                        <span className="detail-label">Quality Improvement</span>
                        <span className="detail-value improvement">
                          <ArrowRight size={16} /> +{(result.score_improvement * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="detail-row">
                        <span className="detail-label">Semantic Improvement</span>
                        <span className="detail-value improvement">
                          <ArrowRight size={16} /> +{(result.semantic_improvement * 100).toFixed(1)}%
                        </span>
                      </div>
                    </>
                  )}
                  <div className="detail-row">
                    <span className="detail-label">Model Engine</span>
                    <span className="detail-value" style={{ display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                      <Cpu size={14} /> {result.model_version}
                    </span>
                  </div>
                  <div className="detail-row">
                    <span className="detail-label">Candidates Evaluated</span>
                    <span className="detail-value" style={{ display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                      <Search size={14} /> {result.candidates_checked}
                    </span>
                  </div>
                </div>
              </div>

              {/* Radar Chart for Deep Analysis */}
              <div className="glass-panel card">
                <div className="card-header">
                  <Zap className="card-icon" />
                  <h3>Multi-dimensional Scoring</h3>
                </div>
                <div className="chart-container" style={{ height: '300px' }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <RadarChart cx="50%" cy="50%" outerRadius="70%" data={radarData}>
                      <PolarGrid stroke="rgba(255,255,255,0.1)" />
                      <PolarAngleAxis dataKey="subject" tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} />
                      <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{ fill: 'transparent' }} />
                      <Radar name="Original" dataKey="A" stroke="var(--text-tertiary)" fill="var(--text-tertiary)" fillOpacity={0.3} />
                      <Radar name="Optimized" dataKey="B" stroke="var(--accent-primary)" fill="var(--accent-primary)" fillOpacity={0.5} />
                      <Legend />
                      <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface-elevated)', border: 'none', borderRadius: '8px' }} />
                    </RadarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Feedback Box */}
              <div className="glass-panel card">
                <div className="card-header">
                  <Info className="card-icon" />
                  <h3>Human Feedback Loop</h3>
                </div>
                
                <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '1rem' }}>
                  Help us improve the quality estimator by providing feedback on this translation.
                </p>

                <div className="feedback-section">
                  <input
                    className="feedback-input"
                    value={correctedTranslation}
                    onChange={(e)=>setCorrectedTranslation(e.target.value)}
                    placeholder="Provide a better translation (optional)..."
                  />
                  <div className="feedback-actions">
                    <button className="feedback-btn good" onClick={()=>sendFeedback("good")}>
                      <ThumbsUp size={18} /> Good Translation
                    </button>
                    <button className="feedback-btn bad" onClick={()=>sendFeedback("bad")}>
                      <ThumbsDown size={18} /> Needs Work
                    </button>
                  </div>
                  {feedbackMessage && (
                    <motion.p 
                      className="feedback-message"
                      initial={{ opacity: 0, y: 5 }}
                      animate={{ opacity: 1, y: 0 }}
                    >
                      {feedbackMessage}
                    </motion.p>
                  )}
                </div>
              </div>

            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}

export default App;

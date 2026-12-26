import { FormEvent, useCallback, useEffect, useState } from "react";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";
type Job = {
  id: string;
  name: string;
  status: JobStatus;
  priority: number;
  config: {
    model: string;
    dataset: string;
    epochs: number;
    batch_size: number;
    learning_rate: number;
    optimizer: string;
  };
  created_at: string;
  error_message?: string | null;
};
type Metric = { step: number; value: number; timestamp: string };
type MetricsResponse = { job_id: string; metrics: Record<string, Metric[]> };

class SessionExpiredError extends Error {}

async function api<T>(path: string, token?: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(`${API_URL}${path}`, { ...options, headers });
  if (!response.ok) {
    if (response.status === 401 && token) {
      throw new SessionExpiredError("Your session expired. Please sign in again.");
    }
    const body = await response.json().catch(() => null);
    const detail = body && typeof body.detail === "string" ? body.detail : response.statusText;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

function App() {
  const [token, setToken] = useState(() => localStorage.getItem("nexusml-token") || "");
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [registering, setRegistering] = useState(false);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selectedJobId, setSelectedJobId] = useState("");
  const [metrics, setMetrics] = useState<Record<string, Metric[]>>({});
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [downloadingJobId, setDownloadingJobId] = useState("");
  const [jobName, setJobName] = useState("ResNet training");
  const [model, setModel] = useState("resnet18");
  const [epochs, setEpochs] = useState(5);
  const [batchSize, setBatchSize] = useState(64);
  const [learningRate, setLearningRate] = useState(0.001);
  const [optimizer, setOptimizer] = useState("adam");
  const [priority, setPriority] = useState(0);
  const [gpuCount, setGpuCount] = useState(0);
  const [memoryGb, setMemoryGb] = useState(8);

  function handleApiError(reason: unknown, fallback: string) {
    if (reason instanceof SessionExpiredError) {
      localStorage.removeItem("nexusml-token");
      setToken("");
      setJobs([]);
      setSelectedJobId("");
      setMetrics({});
      setRegistering(false);
      setPassword("");
      setError(reason.message);
      return;
    }
    setError(reason instanceof Error ? reason.message : fallback);
  }

  const loadJobs = useCallback(async () => {
    if (!token) return;
    try {
      const result = await api<Job[]>("/api/jobs/", token);
      setJobs(result);
      setSelectedJobId((current) => current || result[0]?.id || "");
    } catch (reason) {
      handleApiError(reason, "Could not load jobs");
    }
  }, [token]);

  useEffect(() => {
    if (!token) return;
    let active = true;
    const refresh = async () => {
      try {
        const result = await api<Job[]>("/api/jobs/", token);
        if (active) {
          setJobs(result);
          setSelectedJobId((current) => current || result[0]?.id || "");
        }
      } catch (reason) {
        if (active) handleApiError(reason, "Could not load jobs");
      }
    };
    void refresh();
    const timer = window.setInterval(() => void refresh(), 5000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [token]);

  useEffect(() => {
    if (!selectedJobId || !token) return;
    let active = true;
    const refresh = async () => {
      try {
        const result = await api<MetricsResponse>(`/api/jobs/${selectedJobId}/metrics`, token);
        if (active) setMetrics(result.metrics);
      } catch (reason) {
        if (active) handleApiError(reason, "Could not load metrics");
      }
    };
    void refresh();
    const timer = window.setInterval(() => void refresh(), 5000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [selectedJobId, token]);

  async function handleAuth(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      if (registering) {
        await api("/api/auth/register", undefined, {
          method: "POST",
          body: JSON.stringify({ username, email, password }),
        });
      }
      const form = new URLSearchParams({ username, password });
      const result = await api<{ access_token: string }>("/api/auth/token", undefined, {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body: form,
      });
      localStorage.setItem("nexusml-token", result.access_token);
      setToken(result.access_token);
      setPassword("");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Authentication failed");
    } finally {
      setBusy(false);
    }
  }

  async function submitJob(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const job = await api<Job>("/api/jobs/", token, {
        method: "POST",
        body: JSON.stringify({
          name: jobName,
          priority,
          gpu_count: gpuCount,
          memory_gb: memoryGb,
          config: {
            model,
            dataset: "cifar10",
            epochs,
            batch_size: batchSize,
            learning_rate: learningRate,
            optimizer,
          },
        }),
      });
      setJobs((current) => [job, ...current]);
      setSelectedJobId(job.id);
    } catch (reason) {
      handleApiError(reason, "Could not submit job");
    } finally {
      setBusy(false);
    }
  }

  async function cancelJob(job: Job) {
    setError("");
    try {
      await api(`/api/jobs/${job.id}`, token, { method: "DELETE" });
      await loadJobs();
    } catch (reason) {
      handleApiError(reason, "Could not cancel job");
    }
  }

  async function downloadArtifacts(job: Job) {
    setDownloadingJobId(job.id);
    setError("");
    try {
      const response = await fetch(`${API_URL}/api/jobs/${job.id}/artifacts`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!response.ok) {
        if (response.status === 401) {
          throw new SessionExpiredError("Your session expired. Please sign in again.");
        }
        const body = await response.json().catch(() => null);
        const detail = body && typeof body.detail === "string" ? body.detail : response.statusText;
        throw new Error(detail || `Request failed (${response.status})`);
      }

      const archiveUrl = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = archiveUrl;
      link.download = `nexusml-job-${job.id}-artifacts.zip`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(archiveUrl), 1000);
    } catch (reason) {
      handleApiError(reason, "Could not download job artifacts");
    } finally {
      setDownloadingJobId("");
    }
  }

  function signOut() {
    localStorage.removeItem("nexusml-token");
    setToken("");
    setJobs([]);
    setSelectedJobId("");
    setMetrics({});
    setRegistering(false);
    setPassword("");
    setError("");
  }

  if (!token) {
    return (
      <main className="auth-shell">
        <section className="auth-card">
          <div className="brand-mark">N</div>
          <p className="eyebrow">NEXUSML · TRAINING PLATFORM</p>
          <h1>{registering ? "Create your workspace" : "Welcome back"}</h1>
          <p className="muted">Submit and monitor reproducible PyTorch training jobs.</p>
          <form onSubmit={handleAuth}>
            <label>
              Username
              <input autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} required />
            </label>
            {registering && (
              <label>
                Email
                <input type="email" autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
              </label>
            )}
            <label>
              Password
              <input type="password" autoComplete={registering ? "new-password" : "current-password"} minLength={8} value={password} onChange={(e) => setPassword(e.target.value)} required />
            </label>
            {error && <p className="error">{error}</p>}
            <button className="primary" disabled={busy}>{busy ? "Please wait…" : registering ? "Create account" : "Sign in"}</button>
          </form>
          <button className="text-button" onClick={() => { setRegistering(!registering); setError(""); }}>
            {registering ? "Already registered? Sign in" : "New to NexusML? Create an account"}
          </button>
        </section>
      </main>
    );
  }

  const selectedJob = jobs.find((job) => job.id === selectedJobId);
  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand"><span className="brand-mark small">N</span><span>NexusML</span><span className="tag">MLOps</span></div>
        <div className="topbar-actions"><span className="live"><i /> API connected</span><button className="text-button" onClick={signOut}>Sign out</button></div>
      </header>

      <section className="hero">
        <div>
          <p className="eyebrow">MODEL DEVELOPMENT / JOBS</p>
          <h1>Training workspace</h1>
          <p className="muted">Launch isolated training runs and follow metrics as they arrive.</p>
        </div>
        <div className="summary"><span>{jobs.length}</span><small>Total runs</small></div>
      </section>

      {error && <div className="banner-error" role="alert">{error}<button onClick={() => setError("")}>Dismiss</button></div>}

      <section className="dashboard-grid">
        <aside className="panel create-panel">
          <div className="panel-heading"><div><p className="eyebrow">CONFIGURE</p><h2>New training job</h2></div><span className="icon-badge">+</span></div>
          <form onSubmit={submitJob} className="job-form">
            <label>Job name<input value={jobName} onChange={(e) => setJobName(e.target.value)} required maxLength={255} /></label>
            <div className="form-row">
              <label>Model<select value={model} onChange={(e) => setModel(e.target.value)}><option value="resnet18">ResNet-18</option><option value="resnet50">ResNet-50</option></select></label>
              <label>Dataset<select value="cifar10" disabled><option value="cifar10">CIFAR-10</option></select></label>
            </div>
            <div className="form-row">
              <label>Epochs<input type="number" min="1" max="1000" value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} required /></label>
              <label>Batch size<input type="number" min="1" max="1024" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} required /></label>
            </div>
            <div className="form-row">
              <label>Learning rate<input type="number" min="0.000001" max="1" step="any" value={learningRate} onChange={(e) => setLearningRate(Number(e.target.value))} required /></label>
              <label>Optimizer<select value={optimizer} onChange={(e) => setOptimizer(e.target.value)}><option value="adam">Adam</option><option value="sgd">SGD</option></select></label>
            </div>
            <div className="form-row">
              <label>Priority <span className="hint">(higher runs first)</span><input type="number" min="0" max="10" value={priority} onChange={(e) => setPriority(Number(e.target.value))} /></label>
              <label>GPU count<input type="number" min="0" max="8" value={gpuCount} onChange={(e) => setGpuCount(Number(e.target.value))} /></label>
            </div>
            <label>Memory limit <span className="hint">(GB)</span><input type="number" min="1" max="128" value={memoryGb} onChange={(e) => setMemoryGb(Number(e.target.value))} /></label>
            <button className="primary submit" disabled={busy}>{busy ? "Submitting…" : "Queue training job"}<span>→</span></button>
          </form>
        </aside>

        <div className="main-column">
          <section className="panel jobs-panel">
            <div className="panel-heading"><div><p className="eyebrow">EXECUTION QUEUE</p><h2>Recent jobs <span className="count">{jobs.length}</span></h2></div><button className="refresh" onClick={() => void loadJobs()} aria-label="Refresh jobs">↻</button></div>
            {jobs.length === 0 ? <div className="empty"><div className="empty-icon">⌁</div><h3>No training jobs yet</h3><p>Configure a run to see its live status here.</p></div> :
              <div className="job-list">{jobs.map((job) => (
                <button className={`job-row ${selectedJobId === job.id ? "selected" : ""}`} key={job.id} onClick={() => setSelectedJobId(job.id)}>
                  <span className={`status-dot ${job.status}`} />
                  <span className="job-info"><strong>{job.name}</strong><small>{job.config.model} · {job.config.dataset} · {job.config.epochs} epochs</small></span>
                  <span className={`status-label ${job.status}`}>{job.status}</span>
                  {["queued", "running"].includes(job.status) && <span className="job-cancel" onClick={(event) => { event.stopPropagation(); void cancelJob(job); }}>Cancel</span>}
                </button>
              ))}</div>}
          </section>

          <section className="panel metrics-panel">
            <div className="panel-heading">
              <div><p className="eyebrow">TELEMETRY</p><h2>{selectedJob ? selectedJob.name : "Training metrics"}</h2></div>
              {selectedJob && (
                <div className="metric-actions">
                  <span className={`status-label ${selectedJob.status}`}>{selectedJob.status}</span>
                  <button
                    className="download-artifacts"
                    type="button"
                    disabled={["queued", "running"].includes(selectedJob.status) || downloadingJobId === selectedJob.id}
                    onClick={() => void downloadArtifacts(selectedJob)}
                    title="Download available checkpoints and final model as a ZIP"
                  >
                    {downloadingJobId === selectedJob.id ? "Preparing ZIP…" : "Download artifacts"}
                  </button>
                </div>
              )}
            </div>
            {!selectedJob ? <p className="muted metrics-empty">Select a job to inspect its training metrics.</p> : (
              <>
                <p className="artifact-note">
                  {["queued", "running"].includes(selectedJob.status)
                    ? "Artifacts will be available after this run finishes."
                    : "The ZIP contains any saved checkpoints and the final model."}
                </p>
                <div className="metric-cards">
                  {Object.entries(metrics).length === 0 ? <p className="muted metrics-empty">Metrics will appear when training starts.</p> :
                    Object.entries(metrics).map(([name, values]) => {
                      const latest = values[values.length - 1];
                      return <article className="metric-card" key={name}><span>{name.replaceAll("_", " ")}</span><strong>{latest.value.toFixed(4)}</strong><small>step {latest.step} · {values.length} points</small></article>;
                    })}
                </div>
                {selectedJob.error_message && <p className="error job-error">{selectedJob.error_message}</p>}
                {Object.entries(metrics).some(([, values]) => values.length > 1) && (
                  <div className="metric-charts">
                    {Object.entries(metrics)
                      .filter(([, values]) => values.length > 1)
                      .map(([name, values]) => <MetricChart key={name} name={name} values={values} />)}
                  </div>
                )}
                {Object.entries(metrics).map(([name, values]) => <MetricTable key={name} name={name} values={values} />)}
              </>
            )}
          </section>
        </div>
      </section>
      <footer>PyTorch · PostgreSQL · Redis · Docker-isolated execution</footer>
    </main>
  );
}

function MetricChart({ name, values }: { name: string; values: Metric[] }) {
  const width = 440;
  const height = 170;
  const margin = { top: 12, right: 12, bottom: 24, left: 48 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const minValue = values.reduce((min, metric) => Math.min(min, metric.value), values[0].value);
  const maxValue = values.reduce((max, metric) => Math.max(max, metric.value), values[0].value);
  const valueRange = maxValue - minValue || 1;
  const points = values.map((metric, index) => ({
    x: values.length === 1
      ? margin.left + plotWidth / 2
      : margin.left + (index / (values.length - 1)) * plotWidth,
    y: margin.top + ((maxValue - metric.value) / valueRange) * plotHeight,
  }));
  const path = points
    .map((point, index) => `${index === 0 ? "M" : "L"} ${point.x.toFixed(1)} ${point.y.toFixed(1)}`)
    .join(" ");
  const latest = values[values.length - 1];
  const tone = name.includes("accuracy") ? "blue" : "gold";
  const title = name.replaceAll("_", " ");

  return (
    <article className={`metric-chart ${tone}`}>
      <div className="metric-chart-heading">
        <span>{title}</span>
        <strong>{latest.value.toFixed(3)}</strong>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${title} by training step`}>
        {[0, 0.5, 1].map((fraction) => {
          const y = margin.top + fraction * plotHeight;
          const value = maxValue - fraction * valueRange;
          return (
            <g key={fraction}>
              <line className="chart-grid" x1={margin.left} x2={width - margin.right} y1={y} y2={y} />
              <text className="chart-axis" x={margin.left - 8} y={y + 3} textAnchor="end">{value.toFixed(2)}</text>
            </g>
          );
        })}
        <path className="chart-line" d={path} />
        <circle className="chart-point" cx={points[points.length - 1].x} cy={points[points.length - 1].y} r="4" />
        <text className="chart-axis" x={margin.left} y={height - 5}>{values[0].step}</text>
        <text className="chart-axis" x={width - margin.right} y={height - 5} textAnchor="end">{latest.step}</text>
      </svg>
    </article>
  );
}

function MetricTable({ name, values }: { name: string; values: Metric[] }) {
  return (
    <details className="metric-details">
      <summary>{name.replaceAll("_", " ")} history <span>{values.length} points</span></summary>
      <div className="table-wrap"><table><thead><tr><th>Step</th><th>Value</th><th>Recorded</th></tr></thead><tbody>
        {[...values].reverse().map((metric, index) => <tr key={`${metric.step}-${metric.timestamp}-${index}`}><td>{metric.step}</td><td>{metric.value.toFixed(6)}</td><td>{new Date(metric.timestamp).toLocaleString()}</td></tr>)}
      </tbody></table></div>
    </details>
  );
}

export default App;

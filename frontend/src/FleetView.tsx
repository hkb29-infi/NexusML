import { useEffect, useState } from "react";

import { api } from "./api";

type Gpu = {
  id: string;
  index: number;
  model: string;
  memory_mb: number;
  health: string;
  last_metrics: Record<string, number>;
};
type Node = {
  id: string;
  state: string;
  state_reason: string | null;
  online: boolean;
  job_slots: number;
  memory_gb: number;
  last_seen_at: string;
  gpus: Gpu[];
};
type FleetEvent = {
  id: number;
  node_id: string;
  gpu_id: string | null;
  kind: string;
  code: string | null;
  severity: string;
  occurred_at: string;
};
type Fleet = { nodes: Node[]; events: FleetEvent[] };

const EVENT_LABELS: Record<string, string> = {
  node_joined: "Node joined the fleet",
  gpu_missing: "GPU stopped responding",
  gpu_returned: "GPU is back",
};

// The API sends UTC times without a time zone.
const localTime = (value: string) => new Date(`${value}Z`).toLocaleString();

function FleetView({ token, onError }: { token: string; onError: (reason: unknown) => void }) {
  const [fleet, setFleet] = useState<Fleet | null>(null);

  useEffect(() => {
    let active = true;
    const refresh = async () => {
      try {
        const [nodes, events] = await Promise.all([
          api<Node[]>("/api/fleet/nodes", token),
          api<FleetEvent[]>("/api/fleet/events", token),
        ]);
        if (active) setFleet({ nodes, events });
      } catch (reason) {
        if (active) onError(reason);
      }
    };
    void refresh();
    const timer = window.setInterval(() => void refresh(), 5000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [token]);

  const nodes = fleet?.nodes ?? [];
  const events = fleet?.events ?? [];
  const online = nodes.filter((node) => node.online);

  return (
    <>
      <section className="hero">
        <div>
          <p className="eyebrow">INFRASTRUCTURE / FLEET</p>
          <h1>GPU fleet</h1>
          <p className="muted">See every node and GPU, and what has happened to them.</p>
        </div>
        <div className="summary"><span>{online.length} / {nodes.length}</span><small>Nodes online</small></div>
      </section>

      <div className="main-column">
        <section className="panel fleet-panel">
          <div className="panel-heading"><div><p className="eyebrow">NODES</p><h2>Nodes and GPUs</h2></div></div>
          {!fleet ? <p className="muted">Loading the fleet…</p> : nodes.length === 0 ? (
            <div className="empty">
              <h3>No nodes yet</h3>
              <p>Start three simulated nodes with <code>docker compose --profile fleet up</code>.</p>
            </div>
          ) : nodes.map((node) => <NodeRow key={node.id} node={node} />)}
        </section>

        {events.length > 0 && (
          <section className="panel fleet-panel">
            <div className="panel-heading"><div><p className="eyebrow">HISTORY</p><h2>Recent events</h2></div></div>
            <div className="table-wrap"><table><thead><tr><th>Time</th><th>Node</th><th>Event</th><th>GPU</th></tr></thead><tbody>
              {events.map((event) => (
                <tr key={event.id}>
                  <td>{localTime(event.occurred_at)}</td>
                  <td>{event.node_id}</td>
                  <td className={`severity-${event.severity}`}>{event.kind === "xid" ? `Xid ${event.code} (${event.severity})` : EVENT_LABELS[event.kind] ?? event.kind}</td>
                  <td>{event.gpu_id ?? "—"}</td>
                </tr>
              ))}
            </tbody></table></div>
          </section>
        )}
      </div>
    </>
  );
}

function NodeRow({ node }: { node: Node }) {
  return (
    <article className="node-row">
      <div className="node-info">
        <strong>{node.id}</strong>
        <small>{node.gpus.length} GPUs · {node.memory_gb} GB memory · {node.job_slots} job {node.job_slots === 1 ? "slot" : "slots"}</small>
        <div className="node-labels">
          {/* An offline node's last known "healthy" would be misleading. */}
          {(node.online || node.state !== "healthy") && <span className={`status-label node-${node.state}`}>{node.state}</span>}
          {!node.online && <span className="status-label node-offline">offline</span>}
        </div>
        {!node.online && <small>Last seen {localTime(node.last_seen_at)}</small>}
        {node.state_reason && <small>{node.state_reason}</small>}
      </div>
      <ul className={`gpu-tiles ${node.online ? "" : "stale"}`} aria-label={`GPUs on ${node.id}`}>
        {node.gpus.map((gpu) => <GpuTile key={gpu.id} gpu={gpu} />)}
      </ul>
    </article>
  );
}

function GpuTile({ gpu }: { gpu: Gpu }) {
  const { temperature_c: temperature, corrected_memory_errors: memoryErrors } = gpu.last_metrics;
  return (
    <li className={`gpu-tile gpu-${gpu.health}`} title={gpu.id}>
      <span>GPU {gpu.index}</span>
      <strong>{temperature === undefined ? "—" : `${temperature.toFixed(0)} °C`}</strong>
      <small>{gpu.health === "ok" && memoryErrors !== undefined ? `${memoryErrors} memory errors` : gpu.health}</small>
    </li>
  );
}

export default FleetView;

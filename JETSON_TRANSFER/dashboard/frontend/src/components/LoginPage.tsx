import React, { useState } from 'react';
import { Eye, EyeOff, AlertTriangle } from 'lucide-react';
import logoUrl from '../assets/janyu-logo-dark.png';
import panUrl from '../assets/login-pan.jpg';
import { login } from '../services/api';
import type { SessionInfo } from '../services/api';

interface LoginPageProps {
  onLoggedIn: (session: SessionInfo) => void;
  notice?: string | null;
}

export const LoginPage: React.FC<LoginPageProps> = ({ onLoggedIn, notice }) => {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    if (!username.trim() || !password) {
      setError('Enter your ID and password.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const session = await login(username.trim(), password);
      setPassword('');
      onLoggedIn(session);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Login failed.');
      setPassword('');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login-root">
      <section className="login-visual" aria-hidden="true">
        <img src={panUrl} alt="" className="login-visual-img" />
        <div className="login-visual-shade"></div>
        <div className="login-visual-content">
          <h1 className="login-visual-title">
            Gunny Balls
            <br />
            Vision Inspection
          </h1>
          <p className="login-visual-text">
            Live ball detection on the pelletizer pan, with the result sent straight to the PLC.
          </p>
          <dl className="login-specs">
            <div>
              <dt>Camera</dt>
              <dd>HIKROBOT GigE</dd>
            </div>
            <div>
              <dt>Processing</dt>
              <dd>NVIDIA Jetson Orin Nano</dd>
            </div>
            <div>
              <dt>PLC</dt>
              <dd>Siemens S7-1200</dd>
            </div>
          </dl>
        </div>
      </section>

      <main className="login-panel">
        <form className="login-form" onSubmit={handleSubmit} noValidate>
          <img src={logoUrl} alt="Janyu Tech" className="login-logo" />

          <h2 className="login-heading">Sign in</h2>
          <p className="login-lead">Enter your operator ID and password to open the dashboard.</p>

          {notice && !error && (
            <div className="login-notice" role="status">{notice}</div>
          )}

          <label className="login-label" htmlFor="login-username">ID</label>
          <input
            id="login-username"
            className="login-input"
            type="text"
            autoComplete="username"
            autoCapitalize="none"
            spellCheck={false}
            autoFocus
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            disabled={busy}
          />

          <label className="login-label" htmlFor="login-password">Password</label>
          <div className="login-field">
            <input
              id="login-password"
              className="login-input login-input-password"
              type={showPassword ? 'text' : 'password'}
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              disabled={busy}
            />
            <button
              type="button"
              className="login-eye"
              onClick={() => setShowPassword((v) => !v)}
              aria-label={showPassword ? 'Hide password' : 'Show password'}
              title={showPassword ? 'Hide password' : 'Show password'}
            >
              {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
            </button>
          </div>

          {error && (
            <div className="login-error" role="alert">
              <AlertTriangle size={16} />
              <span>{error}</span>
            </div>
          )}

          <button type="submit" className="login-submit" disabled={busy}>
            {busy ? 'Checking' : 'Sign in'}
          </button>
        </form>

        <p className="login-footnote">
          Authorized operators only. You stay signed in for 12 hours or until you log out.
        </p>
      </main>
    </div>
  );
};

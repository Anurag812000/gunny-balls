import React, { useCallback, useEffect, useState } from 'react';
import { LoginPage } from './LoginPage';
import { AUTH_EXPIRED_EVENT, fetchSession, logout } from '../services/api';
import type { SessionInfo } from '../services/api';

interface AuthGateProps {
  /** Rendered only after login, so no telemetry, video or settings request is made before it. */
  children: (session: { username: string | null; onLogout: () => void }) => React.ReactNode;
}

type GateState = 'checking' | 'unreachable' | 'logged-out' | 'logged-in';

export const AuthGate: React.FC<AuthGateProps> = ({ children }) => {
  const [state, setState] = useState<GateState>('checking');
  const [username, setUsername] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const checkSession = useCallback(async () => {
    try {
      const session = await fetchSession();
      setUsername(session.username);
      setState(session.authenticated ? 'logged-in' : 'logged-out');
    } catch {
      setState('unreachable');
    }
  }, []);

  useEffect(() => {
    void checkSession();
  }, [checkSession]);

  // While the backend is unreachable (e.g. Jetson still booting), keep retrying.
  useEffect(() => {
    if (state !== 'unreachable') return;
    const timer = window.setTimeout(() => void checkSession(), 3000);
    return () => window.clearTimeout(timer);
  }, [state, checkSession]);

  // Any 401 from the backend means the session ended (expired, logged out elsewhere, login changed).
  useEffect(() => {
    const onExpired = () => {
      setState((curr) => {
        if (curr === 'logged-in') {
          setNotice('Your session has ended. Please log in again.');
          return 'logged-out';
        }
        return curr;
      });
    };
    window.addEventListener(AUTH_EXPIRED_EVENT, onExpired);
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, onExpired);
  }, []);

  const handleLoggedIn = useCallback((session: SessionInfo) => {
    setUsername(session.username);
    setNotice(null);
    setState('logged-in');
  }, []);

  const handleLogout = useCallback(() => {
    void logout().finally(() => {
      setUsername(null);
      setNotice('You have been logged out.');
      setState('logged-out');
    });
  }, []);

  if (state === 'logged-in') {
    return <>{children({ username, onLogout: handleLogout })}</>;
  }
  if (state === 'logged-out') {
    return <LoginPage onLoggedIn={handleLoggedIn} notice={notice} />;
  }
  return (
    <div className="login-status-root">
      <div className="login-status font-mono">
        {state === 'checking' ? 'CONNECTING TO DASHBOARD' : 'DASHBOARD NOT REACHABLE, RETRYING'}
      </div>
    </div>
  );
};

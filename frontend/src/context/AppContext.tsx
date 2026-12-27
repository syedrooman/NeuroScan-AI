import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react';
import { fetchHealth, fetchModelInfo } from '../services/api';
import type {
  AnalysisResponse,
  HealthResponse,
  HistoryEntry,
  ModelInfoResponse,
  PageId,
} from '../types';

const HISTORY_STORAGE_KEY = 'neuroscan_ai_history_v1';
const MAX_HISTORY_ITEMS = 50;

interface AppContextValue {
  activePage: PageId;
  setActivePage: (page: PageId) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  refreshHealth: () => Promise<void>;
  modelInfo: ModelInfoResponse | null;
  modelInfoLoading: boolean;
  refreshModelInfo: () => Promise<void>;
  currentAnalysis: AnalysisResponse | null;
  setCurrentAnalysis: (analysis: AnalysisResponse | null) => void;
  history: HistoryEntry[];
  addToHistory: (analysis: AnalysisResponse) => void;
  clearHistory: () => void;
}

const AppContext = createContext<AppContextValue | undefined>(undefined);

function loadHistory(): HistoryEntry[] {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [activePage, setActivePage] = useState<PageId>('dashboard');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(true);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [modelInfoLoading, setModelInfoLoading] = useState<boolean>(true);
  const [currentAnalysis, setCurrentAnalysis] = useState<AnalysisResponse | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>(loadHistory);

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setHealthError(
        err instanceof Error
          ? err.message
          : 'Unable to reach the NeuroScan AI FastAPI backend.'
      );
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const refreshModelInfo = useCallback(async () => {
    setModelInfoLoading(true);
    try {
      const data = await fetchModelInfo();
      setModelInfo(data);
    } catch {
      setModelInfo(null);
    } finally {
      setModelInfoLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    void refreshModelInfo();
  }, [refreshHealth, refreshModelInfo]);

  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(history));
    } catch {
      // Ignore quota errors
    }
  }, [history]);

  const addToHistory = useCallback((analysis: AnalysisResponse) => {
    const entry: HistoryEntry = {
      analysis_id: analysis.analysis_id,
      timestamp: analysis.timestamp,
      filename: analysis.filename,
      file_size_bytes: analysis.file_size_bytes,
      predicted_class: analysis.predicted_class,
      confidence: analysis.confidence,
      probabilities: analysis.probabilities,
      model_version: analysis.model_version,
      processing_time_ms: analysis.processing_time_ms,
    };
    setHistory((prev) => [entry, ...prev].slice(0, MAX_HISTORY_ITEMS));
  }, []);

  const clearHistory = useCallback(() => {
    setHistory([]);
    try {
      localStorage.removeItem(HISTORY_STORAGE_KEY);
    } catch {
      // ignore
    }
  }, []);

  return (
    <AppContext.Provider
      value={{
        activePage,
        setActivePage,
        health,
        healthLoading,
        healthError,
        refreshHealth,
        modelInfo,
        modelInfoLoading,
        refreshModelInfo,
        currentAnalysis,
        setCurrentAnalysis,
        history,
        addToHistory,
        clearHistory,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useAppContext(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) {
    throw new Error('useAppContext must be used inside AppProvider');
  }
  return ctx;
}

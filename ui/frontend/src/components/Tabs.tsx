export interface TabItem {
  key: string;
  label: string;
}

interface Props {
  tabs: TabItem[];
  active: string;
  onChange: (key: string) => void;
  disabled?: boolean;
}

export default function Tabs({ tabs, active, onChange, disabled }: Props) {
  return (
    <div className="tabbar" role="tablist">
      {tabs.map((t) => (
        <button
          key={t.key}
          role="tab"
          aria-selected={active === t.key}
          className={`tab${active === t.key ? " tab-active" : ""}`}
          onClick={() => onChange(t.key)}
          disabled={disabled}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

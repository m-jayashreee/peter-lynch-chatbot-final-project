import { Link } from "react-router-dom";
import { MessageSquare, Table2, ScatterChart, ArrowRight, Sprout, Building2, Rocket, RefreshCw, LifeBuoy, Gem } from "lucide-react";
import { Card } from "../components/Card";
import { usePortfolio } from "../context/PortfolioContext";

const FEATURES = [
  {
    to: "/chat",
    icon: MessageSquare,
    title: "Ask Lynch",
    text: "A RAG chatbot over ~4,900 Peter Lynch Q&A pairs, with cited sources. Mention a ticker like $AAPL to get a Lynch-style read on live numbers.",
    cta: "Start a conversation",
  },
  {
    to: "/dashboard",
    icon: Table2,
    title: "Ratio Dashboard",
    text: "Key financial ratios (fin_data_df) for every selected stock: P/E, PEG, growth, ROE, margins, debt, cash, with plain-English explanations.",
    cta: "Open the dashboard",
  },
  {
    to: "/long-short",
    icon: ScatterChart,
    title: "Long / Short",
    text: "K-means value-quality clustering of your selection, with the cluster figure and the recommended long and short lists.",
    cta: "Run the clustering",
  },
];

const CATEGORIES = [
  { icon: Sprout, name: "Slow growers", text: "Large, mature firms growing about as fast as the economy. Owned mostly for the dividend." },
  { icon: Building2, name: "Stalwarts", text: "Big companies growing 10-12% a year. Good protection in a downturn; sell after a 30-50% gain." },
  { icon: Rocket, name: "Fast growers", text: "Small, aggressive firms growing 20-25% a year. Lynch's favourite source of ten-baggers." },
  { icon: RefreshCw, name: "Cyclicals", text: "Profits rise and fall with the economy: autos, airlines, steel. Timing the cycle is everything." },
  { icon: LifeBuoy, name: "Turnarounds", text: "Battered or near-bankrupt firms that can recover. Little to do with the overall market." },
  { icon: Gem, name: "Asset plays", text: "Companies sitting on something valuable the market has overlooked: cash, land, patents." },
];

export default function HomePage() {
  const { tickers } = usePortfolio();
  return (
    <div className="mx-auto max-w-7xl px-6 py-10">
      {/* Hero: text on the left, Lynch's photo blended into the right side */}
      <section className="relative min-h-[440px] overflow-hidden rounded-3xl bg-gradient-to-r from-emerald-800 via-emerald-900 to-emerald-950 text-white shadow-lg">
        <div className="absolute -left-24 -top-24 h-80 w-80 rounded-full bg-emerald-400/15 blur-3xl" />

        {/* Photo (public/peter-lynch.jpg); hidden on small screens */}
        <div className="absolute inset-y-0 right-0 hidden w-[46%] md:block">
          <img
            src="/peter-lynch.jpg"
            alt="Peter Lynch"
            onError={(e) => (e.currentTarget.style.display = "none")}
            style={{
              // fade the photo's left edge into the green background
              maskImage: "linear-gradient(to right, transparent 0%, black 45%)",
              WebkitMaskImage: "linear-gradient(to right, transparent 0%, black 45%)",
            }}
            className="h-full w-full object-cover object-[center_20%]"
          />

          <blockquote className="absolute bottom-6 right-6 w-72 rounded-2xl border border-white/10 bg-emerald-950/75 p-5 shadow-xl backdrop-blur-md">
            <span className="block text-2xl font-bold leading-none text-amber-300">&ldquo;</span>
            <p className="mt-1 text-base font-semibold leading-snug text-white">
              Know what you own, and know why you own it.
            </p>
            <footer className="mt-3 text-[11px] font-medium uppercase tracking-[0.18em] text-emerald-200/80">
              — Peter Lynch
            </footer>
          </blockquote>
        </div>

        <div className="relative flex min-h-[440px] max-w-xl flex-col justify-center px-8 py-14 md:px-14">
          <p className="mb-4 w-fit rounded-full border border-white/15 bg-white/5 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.2em] text-emerald-100">
            Fidelity Magellan · 1977 – 1990
          </p>
          <h1 className="text-4xl font-bold leading-tight tracking-tight md:text-5xl">
            Invest in what you know.
          </h1>
          <p className="mt-4 text-base text-emerald-50/90">
            Lynch ran Fidelity's Magellan Fund from 1977 to 1990 and made it one of the best-performing funds
            in the world. This app combines a chatbot trained on his ideas with live ratio analysis and a
            value-quality stock screen.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link
              to="/chat"
              className="flex items-center gap-2 rounded-xl bg-white px-5 py-2.5 text-sm font-semibold text-emerald-800 hover:bg-emerald-50"
            >
              <MessageSquare size={16} /> Ask Lynch
            </Link>
            <Link
              to="/dashboard"
              className="flex items-center gap-2 rounded-xl border border-white/30 px-5 py-2.5 text-sm font-semibold text-white hover:bg-white/10"
            >
              Analyse {tickers.length || 30} stocks <ArrowRight size={16} />
            </Link>
          </div>
        </div>
      </section>

      {/* Three components */}
      <section className="mt-10 grid gap-5 md:grid-cols-3">
        {FEATURES.map(({ to, icon: Icon, title, text, cta }) => (
          <Link key={to} to={to} className="group">
            <Card className="h-full p-6 transition-all group-hover:-translate-y-0.5 group-hover:border-emerald-300 group-hover:shadow-md dark:group-hover:border-emerald-500/40">
              <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600 dark:bg-emerald-500/10 dark:text-emerald-400">
                <Icon size={22} />
              </div>
              <h3 className="text-lg font-semibold text-slate-900 dark:text-slate-100">{title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-500 dark:text-slate-400">{text}</p>
              <p className="mt-4 flex items-center gap-1 text-sm font-medium text-emerald-600 dark:text-emerald-400">
                {cta} <ArrowRight size={14} className="transition-transform group-hover:translate-x-0.5" />
              </p>
            </Card>
          </Link>
        ))}
      </section>

      {/* Six categories */}
      <section className="mt-14">
        <h2 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
          Lynch's six stock categories
        </h2>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Before buying, Lynch sorted every company into one of six groups, because each one calls for different
          expectations. The dashboard gives a rough first guess for each stock.
        </p>
        <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {CATEGORIES.map(({ icon: Icon, name, text }) => (
            <Card key={name} className="flex gap-4 p-5">
              <Icon size={22} className="mt-0.5 shrink-0 text-emerald-600 dark:text-emerald-400" />
              <div>
                <h3 className="font-semibold text-slate-900 dark:text-slate-100">{name}</h3>
                <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">{text}</p>
              </div>
            </Card>
          ))}
        </div>
      </section>

      {/* PEG callout */}
      <section className="mt-14 grid gap-5 md:grid-cols-3">
        <Card className="p-6 md:col-span-2">
          <h3 className="font-semibold text-slate-900 dark:text-slate-100">The PEG ratio</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-500 dark:text-slate-400">
            Lynch judged a P/E against the company's growth rate. A P/E roughly equal to the growth rate (PEG ≈ 1)
            is fairly priced; half the growth rate is very attractive; twice the growth rate is a warning sign.
            The dashboard colours every PEG with these thresholds.
          </p>
        </Card>
        <Card className="flex flex-col justify-center gap-2 p-6">
          {[
            ["≤ 0.5", "Attractive", "bg-emerald-500"],
            ["0.5 – 2.0", "Fair", "bg-amber-500"],
            ["> 2.0", "Unattractive", "bg-rose-500"],
          ].map(([range, label, dot]) => (
            <div key={label} className="flex items-center justify-between text-sm">
              <span className="flex items-center gap-2 text-slate-600 dark:text-slate-300">
                <span className={`h-2.5 w-2.5 rounded-full ${dot}`} /> {label}
              </span>
              <span className="font-mono text-slate-500">{range}</span>
            </div>
          ))}
        </Card>
      </section>
    </div>
  );
}

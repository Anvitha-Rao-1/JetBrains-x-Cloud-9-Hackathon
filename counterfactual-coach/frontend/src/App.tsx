import { useState } from "react"

function App() {
  const [activeTab, setActiveTab] = useState("dashboard")

  return (
    <div className="min-h-screen bg-[#0f1115] flex">

      {/*Sidebar*/}
      <aside className="w-64 shrink-0 min-h-screen bg-[#17191f] border-r border-white/10 flex flex-col justify-between">

        {/* Top section */}
        <div>
          {/* Branding */}
          <div className="p-6 border-b border-white/10">
            <div className="flex items-center gap-3"><a href="#" className="flex items-center gap-3">
              <div className="w-10 h-10 bg-[#ff4655] rounded flex items-center justify-center">
                <span className="text-white font-black text-xl">C</span>
              </div>

              <div>
                <h1 className="text-sm font-black tracking-wider text-white">
                  COUNTERFACTUAL
                </h1>
                <p className="text-[10px] tracking-[2px] text-[#ff4655]">
                  COACH
                </p>
              </div>
            </a>
            </div>
          </div>

          {/* Navigation */}
          <nav className="p-4 mt-4">

            <p className="text-[10px] font-bold tracking-[2px] text-gray-500 px-3 mb-3">
              WORKSPACE
            </p>

            <div className="space-y-1">
              <button
                onClick={() => setActiveTab("dashboard")}
                className={`flex items-center gap-3 px-3 py-3 rounded transition-colors w-full ${
                  activeTab === "dashboard"
                    ? "bg-[#ff4655]/10 border-l-2 border-[#ff4655] text-white"
                    : "text-gray-400 hover:bg-white/5 hover:text-white"
                }`}
              >
                <span>▦</span>
                <span className="text-sm font-semibold">Dashboard</span>
              </button>

              <button
                onClick={() => setActiveTab("matches")}
                className={`flex items-center gap-3 px-3 py-3 rounded transition-colors w-full ${
                  activeTab === "matches"
                    ? "bg-[#ff4655]/10 border-l-2 border-[#ff4655] text-white"
                    : "text-gray-400 hover:bg-white/5 hover:text-white"
                }`}
              >
                <span>◎</span>
                <span className="text-sm">Matches</span>
              </button>

              <button
                onClick={() => setActiveTab("scenarios")}
                className={`flex items-center gap-3 px-3 py-3 rounded transition-colors w-full ${
                  activeTab === "scenarios"
                    ? "bg-[#ff4655]/10 border-l-2 border-[#ff4655] text-white"
                    : "text-gray-400 hover:bg-white/5 hover:text-white transition-colors"
                }`}
              >
                <span>⌘</span>
                <span className="text-sm">Scenarios</span>
              </button>

              <button
                onClick={() => setActiveTab("simulations")}
                className={`flex items-center gap-3 px-3 py-3 rounded transition-colors w-full ${
                  activeTab === "simulations"
                    ? "bg-[#ff4655]/10 border-l-2 border-[#ff4655] text-white"
                    : "text-gray-400 hover:bg-white/5 hover:text-white"
                }`}
              >
                <span>◈</span>
                <span className="text-sm">Simulations</span>
              </button>

            </div>

            <p className="text-[10px] font-bold tracking-[2px] text-gray-500 px-3 mt-10 mb-3">
              SYSTEM
            </p>

            <button
              onClick={() => setActiveTab("settings")}
              className={`flex items-center gap-3 px-3 py-3 rounded transition-colors w-full ${
                activeTab === "settings"
                  ? "bg-[#ff4655]/10 border-l-2 border-[#ff4655] text-white"
                  : "text-gray-400 hover:bg-white/5 hover:text-white"
              }`}
            >
              <span>⚙</span>
              <span className="text-sm">Settings</span>
            </button>

          </nav>
        </div>

        {/* Bottom section */}
        <div className="p-4 border-t border-white/10">
          <div className="bg-[#22252d] rounded p-3 hover:bg-amber-50/10 transition-colors">
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-green-500"></span>
              <span className="text-xs text-gray-300">SYSTEM ONLINE</span>
            </div>
            <p className="text-[10px] text-gray-500 mt-2">
              COUNTERFACTUAL COACH · v0.1
            </p>
          </div>
        </div>

      </aside>
      {/*no way i did this*/}

      {/*Main Content*/}
      

    </div>
  )
}

export default App
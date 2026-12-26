function App() {
  return (
    <div className="min-h-screen bg-[#0f1115] flex">

      {/*Sidebar*/}
      <aside className="w-64 shrink-0 bg-[#17191f] p-6">
        <h1 className="text-2xl font-bold leading-tight text-[#ff4655]">
          COUNTERFACTUAL COACH
        </h1>

        <nav className="mt-12 space-y-4 text-[#ff4655]">
          <a href="#" className="block rounded-lg text-amber-50"> Dashboard </a>
          <a href="#" className="block rounded-lg text-amber-50"> Matches </a>
          <a href="#" className="block rounded-lg text-amber-50"> Scenarions </a>
          <a href="#" className="block rounded-lg text-amber-50"> Simulation </a>
        </nav>
      </aside>

      {/*Main Content*/}
      <main className="flex-1 min-w-0 p-6">
        <header className="mb-4 text-amber-50">
          <h2> Main </h2>
        </header>
      </main>

    </div>
  )
}

export default App
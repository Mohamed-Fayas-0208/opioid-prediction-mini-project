// src/App.jsx
import React, { useState } from "react";
import { Card, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";

function App() {
  const [formData, setFormData] = useState({
    id: "",
    name: "",
    age: "",
    gender: "",
    income: "",
    Oxycodone: 0,
    Hydrocodone: 0,
    Morphine: 0,
    Hydromorphone: 0,
    Fentanyl: 0,
    Oxymorphone: 0,
    Tapentadol: 0,
    Codeine: 0,
    Tramadol: 0,
    diagnosis: "",
    procedures: "",
    Total_Opiod: 0,
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  // Handle form change
  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData((prev) => ({
      ...prev,
      [name]: value,
    }));
  };
  //reorder function
  function reorderPatientData(data) {
    // force numbers for numeric fields
    const num = (v) => (v === "" || v === null ? 0 : Number(v));
  
    const orderedKeys = [
      "id",
      "name",
      "age",
      "gender",
      "income",
      "Oxycodone",
      "Hydrocodone",
      "Morphine",
      "Hydromorphone",
      "Fentanyl",
      "Oxymorphone",
      "Tapentadol",
      "Codeine",
      "Tramadol",
      "diagnosis",
      "procedures",
      "Total_Opiod",
    ];
  
    const reordered = {};
  
    for (const key of orderedKeys) {
      if (data.hasOwnProperty(key)) {
        reordered[key] =
          ["age", "income", "Oxycodone", "Hydrocodone", "Morphine", "Hydromorphone",
           "Fentanyl", "Oxymorphone", "Tapentadol", "Codeine", "Tramadol", "Total_Opiod"
          ].includes(key)
            ? num(data[key])
            : data[key];
      }
    }
  
    return reordered;
  }
  
  
  // Submit to Flask backend
  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setResult(null);

    try {
      const reorderdata=reorderPatientData(formData)
      console.log(reorderdata)
      const response = await fetch("http://localhost:5000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reorderdata),
      });

      const data = await response.json();
      setResult(data);
    } catch (error) {
      setResult({ error: error.message });
    } finally {
      setLoading(false);
    }
  };

  // Parse AI analysis into numbered list
  const formatSuggestions = (text) => {
    if (!text) return [];
    return text
      .split(/\n\d+\.\s+/) // split at numbered points
      .map((t) => t.trim())
      .filter((t) => t.length > 0);
  };

  return (
    <div className="min-h-screen bg-gray-100 flex flex-col items-center p-6">
      <h1 className="text-2xl font-bold mb-6">Opioid Risk Prediction</h1>

      {/* Input Form */}
      <Card className="w-full max-w-3xl mb-6 shadow-lg">
        <CardContent className="p-6">
          <form onSubmit={handleSubmit} className="grid grid-cols-2 gap-4">
            {/* Patient Info */}
            <div className="flex flex-col space-y-1">
              <Label htmlFor="id">Patient ID</Label>
              <Input id="id" name="id" value={formData.id} onChange={handleChange} />
            </div>

            <div className="flex flex-col space-y-1">
              <Label htmlFor="name">Name</Label>
              <Input id="name" name="name" value={formData.name} onChange={handleChange} />
            </div>

            <div className="flex flex-col space-y-1">
              <Label htmlFor="age">Age</Label>
              <Input id="age" name="age" type="number" value={formData.age} onChange={handleChange} />
            </div>

            <div className="flex flex-col space-y-1">
              <Label htmlFor="gender">Gender (M/F)</Label>
              <Input id="gender" name="gender" value={formData.gender} onChange={handleChange} />
            </div>

            <div className="flex flex-col space-y-1 col-span-2">
              <Label htmlFor="income">Income</Label>
              <Input id="income" name="income" type="number" value={formData.income} onChange={handleChange} />
            </div>

            {/* Medications */}
            <div className="col-span-2 grid grid-cols-2 gap-4">
              {[
                "Oxycodone",
                "Hydrocodone",
                "Morphine",
                "Hydromorphone",
                "Fentanyl",
                "Oxymorphone",
                "Tapentadol",
                "Codeine",
                "Tramadol",
              ].map((drug) => (
                <div key={drug} className="flex flex-col space-y-1">
                  <Label htmlFor={drug}>{drug}</Label>
                  <Input
                    id={drug}
                    name={drug}
                    type="number"
                    placeholder={`Enter ${drug} value`}
                    value={formData[drug]}
                    onChange={handleChange}
                  />
                </div>
              ))}
            </div>

            {/* Diagnosis */}
            <div className="flex flex-col space-y-1 col-span-2">
              <Label htmlFor="diagnosis">Diagnosis</Label>
              <Textarea
                id="diagnosis"
                name="diagnosis"
                placeholder="Diagnosis (comma separated)"
                value={formData.diagnosis}
                onChange={handleChange}
              />
            </div>

            {/* Procedures */}
            <div className="flex flex-col space-y-1 col-span-2">
              <Label htmlFor="procedures">Procedures</Label>
              <Textarea
                id="procedures"
                name="procedures"
                placeholder="Procedures (comma separated)"
                value={formData.procedures}
                onChange={handleChange}
              />
            </div>

            {/* Total Opioid */}
            <div className="flex flex-col space-y-1 col-span-2">
              <Label htmlFor="Total_Opiod">Total Opioid</Label>
              <Input
                id="Total_Opiod"
                name="Total_Opiod"
                type="number"
                value={formData.Total_Opiod}
                onChange={handleChange}
              />
            </div>

            <Button type="submit" disabled={loading} className="col-span-2">
              {loading ? "Predicting..." : "Get Prediction"}
            </Button>
          </form>
        </CardContent>
      </Card>

      {/* Result Display */}
      {result && (
        <Card className="w-full max-w-3xl shadow-lg">
          <CardContent className="p-6">
            {result.error ? (
              <p className="text-red-500">Error: {result.error}</p>
            ) : (
              <>
                <h2 className="text-xl font-semibold mb-4">
                  {result.risk_prediction}
                </h2>
                <h3 className="font-medium mb-2">AI Suggestions:</h3>
                <ul className="list-decimal list-inside space-y-2 text-gray-700">
                  {formatSuggestions(result.ai_analysis).map((point, idx) => (
                    <li key={idx}>{point}</li>
                  ))}
                </ul>
              </>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}

export default App;

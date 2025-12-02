#!/bin/bash
# Script de test pour l'API RAG
# Usage: ./test_api.sh

BASE_URL="http://localhost:8000"

echo "🧪 Test de l'API RAG"
echo "==================="
echo ""

# Test 1: Health check
echo "1️⃣  Test Health Check"
curl -s -X GET "$BASE_URL/health" | python3 -m json.tool
echo ""
echo ""

# Test 2: Load document
echo "2️⃣  Chargement du document"
curl -s -X POST "$BASE_URL/load_document" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "123",
    "filename": "כתב שירות רפואה משלימה.pdf"
  }' | python3 -m json.tool
echo ""
echo ""

# Attendre un peu pour l'initialisation
echo "⏳ Attente de l'initialisation du pipeline..."
sleep 3
echo ""

# Test 3: Ask a question
echo "3️⃣  Poser une question: כמה טיפולים מכוסים?"
curl -s -X POST "$BASE_URL/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "123",
    "input": "כמה טיפולים מכוסים?"
  }' | python3 -m json.tool
echo ""
echo ""

# Test 4: Get result
echo "4️⃣  Récupérer le résultat"
curl -s -X GET "$BASE_URL/result/123" | python3 -m json.tool
echo ""
echo ""

# Test 5: Ask another question
echo "5️⃣  Poser une autre question: כמה יעלה לי ביטוח טיפולי אקופונקטורה?"
curl -s -X POST "$BASE_URL/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "123",
    "input": "כמה יעלה לי ביטוח טיפולי אקופונקטורה?"
  }' | python3 -m json.tool
echo ""
echo ""

# Test 6: Test error handling - ID not found
echo "6️⃣  Test gestion d'erreur: ID inexistant"
curl -s -X GET "$BASE_URL/result/999" | python3 -m json.tool
echo ""
echo ""

echo "✅ Tests terminés!"


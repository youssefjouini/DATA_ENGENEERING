let originalData = [];

// Function to parse CSV
function parseCSV(csv) {
  const lines = csv.split('\n');
  const headers = lines[0].split(',');
  const data = [];
  for (let i = 1; i < lines.length; i++) {
    const values = lines[i].split(',');
    if (values.length === headers.length) {
      const obj = {};
      headers.forEach((h, j) => obj[h.trim()] = values[j].trim());
      data.push(obj);
    }
  }
  return data;
}

function calculateAndPost() {
    // Perform calculations
    const activeFlyers = originalData.filter(d => !d['Cancellation Year']).length;
    let top3 = [...originalData].sort((a, b) => parseFloat((b.CLV || '0').replace(/,/g, '')) - parseFloat((a.CLV || '0').replace(/,/g, ''))).slice(0, 3);

    // Initial post of top3
    postMessage({ chartId: 'top3', payload: top3 });

    // The rest of the calculations...
    const monthGroups = {};
    originalData.forEach(d => {
      const month = parseInt(d['Enrollment Month']);
      if (!monthGroups[month]) monthGroups[month] = [];
      monthGroups[month].push(parseFloat(d.CLV || 0));
    });
    const months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
    const avgCLV = months.map((_, i) => {
      const m = i + 1;
      const vals = monthGroups[m] || [];
      return vals.length ? vals.reduce((a,b)=>a+b,0)/vals.length : 0;
    });
    const meanCLV = avgCLV.reduce((a,b)=>a+b,0)/avgCLV.length;
    const maxCLV = Math.max(...avgCLV);
    const minCLV = Math.min(...avgCLV);

    const cardCounts = {};
    originalData.forEach(d => {
      const card = d['Loyalty Card'];
      cardCounts[card] = (cardCounts[card] || 0) + 1;
    });
    const cardNames = Object.keys(cardCounts);
    const cardValues = cardNames.map(name => cardCounts[name]);
    const totalCustomers = cardValues.reduce((a,b)=>a+b,0);
    const maxIndex = cardValues.indexOf(Math.max(...cardValues));
    const mostPopularCard = cardNames[maxIndex];

    const enrollByYear = {};
    originalData.forEach(d => {
      const year = d['Enrollment Year'];
      enrollByYear[year] = (enrollByYear[year] || 0) + 1;
    });
    const years = Object.keys(enrollByYear).sort();
    const enrollCounts = years.map(y => enrollByYear[y]);
    const totalEnrollments = enrollCounts.reduce((a,b)=>a+b,0);
    const maxEnrollYear = years[enrollCounts.indexOf(Math.max(...enrollCounts))];
    
    const clvByYear = {};
    originalData.forEach(d => {
      const year = d['Enrollment Year'];
      if (!clvByYear[year]) clvByYear[year] = [];
      clvByYear[year].push(parseFloat(d.CLV || 0));
    });
    const avgCLVByYear = years.map(y => {
      const vals = clvByYear[y] || [];
      return vals.length ? vals.reduce((a,b)=>a+b,0)/vals.length : 0;
    });
    const meanCLVByYear = avgCLVByYear.reduce((a,b)=>a+b,0)/avgCLVByYear.length;
    const maxCLVByYear = Math.max(...avgCLVByYear);
    const minCLVByYear = Math.min(...avgCLVByYear);
    
    postMessage({ chartId: 'activeFlyers', payload: activeFlyers });
    postMessage({ 
      chartId: 'engagementChart', 
      payload: {
        series: [{ name: 'Average CLV', data: avgCLV }],
        categories: months,
        stats: { mean: meanCLV, max: maxCLV, min: minCLV }
      }
    });
    postMessage({
      chartId: 'cardOverviewChart',
      payload: {
        series: cardValues,
        labels: cardNames,
        stats: { total: totalCustomers, popular: mostPopularCard }
      }
    });
    postMessage({
      chartId: 'enrollmentLineChart',
      payload: {
        series: [{ name: 'Enrollments', data: enrollCounts }],
        categories: years,
        stats: { total: totalEnrollments, peak: maxEnrollYear }
      }
    });
    postMessage({
      chartId: 'cardTypeDonutChart',
      payload: {
        series: cardValues,
        labels: cardNames,
        stats: { total: totalCustomers, popular: mostPopularCard }
      }
    });
    postMessage({
      chartId: 'enrollmentBarChart',
      payload: {
        series: [{ name: 'Enrollments', data: enrollCounts }],
        categories: years,
        stats: { total: totalEnrollments, peak: maxEnrollYear }
      }
    });
    postMessage({
      chartId: 'engagementLineChart',
      payload: {
        series: [{ name: 'Avg CLV', data: avgCLVByYear }],
        categories: years,
        stats: { mean: meanCLVByYear, max: maxCLVByYear, min: minCLVByYear }
      }
    });
}


self.onmessage = function(e) {
    const { action, payload } = e.data;
    if (action === 'sort') {
        let sortedTop3;
        if (payload === 'clv_high_low') {
            sortedTop3 = [...originalData].sort((a, b) => parseFloat((b.CLV || '0').replace(/,/g, '')) - parseFloat((a.CLV || '0').replace(/,/g, ''))).slice(0, 3);
        } else if (payload === 'clv_low_high') {
            sortedTop3 = [...originalData].sort((a, b) => parseFloat((a.CLV || '0').replace(/,/g, '')) - parseFloat((b.CLV || '0').replace(/,/g, ''))).slice(0, 3);
        }
        postMessage({ chartId: 'top3', payload: sortedTop3 });
    }
}


// Fetch and process data
fetch('/assets/data/Customer Loyalty History.csv')
  .then(response => response.text())
  .then(csvDataRaw => {
    originalData = parseCSV(csvDataRaw);
    calculateAndPost();
  })
  .catch(error => {
    console.error('Error in worker:', error);
  });

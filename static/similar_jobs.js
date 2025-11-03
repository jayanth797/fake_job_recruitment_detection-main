// Function to display similar jobs
function displaySimilarJobs(similarJobs) {
    const similarJobsSection = document.getElementById('similarJobsSection');
    const similarJobsList = document.getElementById('similarJobsList');
    
    if (similarJobs && similarJobs.length > 0) {
        similarJobsSection.style.display = 'block';
        similarJobsList.innerHTML = '';
        
        similarJobs.forEach(job => {
            const jobCard = document.createElement('div');
            jobCard.className = 'similar-job-card';
            
            const similarity = Math.round(job.similarity_score * 100);
            
            jobCard.innerHTML = `
                <div class="similar-job-title">${job.title}</div>
                <div class="similar-job-company">${job.company}</div>
                <div class="similar-job-similarity">${similarity}% similar to your posting</div>
                ${job.is_fraudulent ? '<div class="similar-job-warning"><i class="fas fa-exclamation-triangle"></i> This posting was marked as potentially fraudulent</div>' : ''}
            `;
            
            similarJobsList.appendChild(jobCard);
        });
    } else {
        similarJobsSection.style.display = 'none';
    }
} 